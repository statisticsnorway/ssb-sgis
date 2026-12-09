import os
import abc
import datetime
import json
import re
from collections.abc import Iterable
from io import BytesIO
from pathlib import Path
from typing import Any, Literal
import time
from urllib.request import urlopen
import urllib

import folium
import numpy as np
import pandas as pd
import requests
import shapely
from geopandas import GeoDataFrame
from geopandas import GeoSeries
from requests.auth import HTTPBasicAuth
from shapely import Geometry
from shapely import get_exterior_ring
from shapely import make_valid
from shapely import polygons
from shapely import set_precision
from shapely import simplify
from shapely.errors import GEOSException
import urllib3

from ..geopandas_tools.conversion import to_gdf
from ..geopandas_tools.conversion import to_shapely
from ..geopandas_tools.sfilter import sfilter
from ..raster.image_collection import Band

DEFAULT_YEARS: tuple[int] = tuple(
    range(
        int(datetime.datetime.now().year) - 20,
        int(datetime.datetime.now().year) + 1,
    )
)


class WmsLoader(abc.ABC):
    """Abstract base class for wms loaders.

    Child classes must implement the method 'get_tiles',
    which should return a list of folium.WmsTileLayer.
    """

    _min_year: int = 1900

    @abc.abstractmethod
    def filter_tiles(
        self, mask: GeoDataFrame | GeoSeries | Geometry | tuple[float]
    ) -> list[str]:
        """Filter relevant dates with pandas and geopandas because fast."""

    @abc.abstractmethod
    def get_tiles(self, bbox: Any, max_zoom: int = 40) -> list[folium.WmsTileLayer]:
        """Get all tiles intersecting with a bbox."""

    @abc.abstractmethod
    def load_tiles(self) -> None:
        """Load all tiles into self._tiles.

        Not needed in sgis.explore.
        """
        pass

    def __repr__(self) -> str:
        """Print representation."""
        return str(self)

    def __str__(self) -> str:
        """String representation."""

        def maybe_to_string(value: Any):
            if isinstance(value, str):
                return f"'{value}'"
            return value

        txt = ", ".join(
            f"{k}={maybe_to_string(v)}"
            for k, v in self.__dict__.items()
            if not k.startswith("_")
        )
        return f"{self.__class__.__name__}({txt})"


class NorgeIBilderWms(WmsLoader):
    """Loads Norge i bilder tiles as folium.WmsTiles.

    Args:
        years: list of years to search for images.
        contains: substrings to include in image search.
        not_contains: substrings to exclude in image search.
        show: Whether to show all layers upon initialisation of the map.
        _use_json: Whether to use pre-made json file of image names and bounds/masks
            if all years are within range. Defaults to True (much faster).
    """

    load_url: str = (
        "https://wms.geonorge.no/skwms1/wms.nib-prosjekter?SERVICE=WMS&REQUEST=GetCapabilities"
    )
    get_url: str = "https://wms.geonorge.no/skwms1/wms.nib-prosjekter"
    polygon_mask_url: str = (
        "https://wms.geonorge.no/skwms1/wms.nib-mosaikk?SERVICE=WMS&REQUEST=GetCapabilities"
    )

    _min_year: int = 1935
    _json_path = Path(__file__).parent / "norge_i_bilder.json"

    wms_class: type = folium.WmsTileLayer

    def __init__(
        self,
        years: Iterable[int | str] = DEFAULT_YEARS,
        contains: str | Iterable[str] | None = None,
        not_contains: str | Iterable[str] | None = None,
        show: bool | Iterable[int] | int = False,
        json_mode: Literal["read", "append", "overwrite"] = "read",
    ) -> None:
        """Initialiser."""
        self.years = [int(year) for year in years]
        self.contains = contains
        self.not_contains = not_contains
        self.show = show
        self.json_mode = json_mode

        if self.json_mode not in ["read", "append", "overwrite"]:
            raise ValueError(
                f"Invalid json_mode: {self.json_mode}. Must be one of 'read', 'append', or 'overwrite'."
            )

        if self.json_mode in ["read", "append"]:
            self._load_from_json()
        else:
            self._tiles = {}

    def load_tiles(
        self, years: Iterable[int | str] | None = None, verbose: bool = False
    ) -> None:
        """Load all Norge i bilder tiles."""
        years = [str(y) for y in years or self.years]
        for i in range(5):
            try:
                self._load_tiles(years=[str(y) for y in years], verbose=verbose)
                break
            except (urllib.error.HTTPError, urllib3.exceptions.HTTPError) as e:
                if i == 4:
                    raise e
                print(f"Error loading tiles: {e}. Retrying...")
            time.sleep(2**i + 1)

        if verbose:
            print(f"{len(self._tiles)=}")
        masks = self._get_norge_i_bilder_polygon_masks(years=years, verbose=verbose)
        self._add_polygon_masks(masks)
        self._add_dates()

    def _load_tiles(self, years: Iterable[str], verbose: bool = False) -> None:
        """Load all Norge i bilder tiles into self._tiles."""
        name_pattern = r"<Name>(.*?)</Name>"
        bbox_pattern = (
            r"<EX_GeographicBoundingBox>.*?"
            r"<westBoundLongitude>(.*?)</westBoundLongitude>.*?"
            r"<eastBoundLongitude>(.*?)</eastBoundLongitude>.*?"
            r"<southBoundLatitude>(.*?)</southBoundLatitude>.*?"
            r"<northBoundLatitude>(.*?)</northBoundLatitude>.*?</EX_GeographicBoundingBox>"
        )

        with urlopen(self.load_url, timeout=300) as file:
            xml_data: str = file.read().decode("utf-8")

            for text in xml_data.split('<Layer queryable="1">')[1:]:

                # Extract bounding box values
                bbox_match = re.search(bbox_pattern, text, re.DOTALL)
                if bbox_match:
                    minx, maxx, miny, maxy = (
                        float(bbox_match.group(i)) for i in [1, 2, 3, 4]
                    )
                    this_bbox = shapely.box(minx, miny, maxx, maxy)
                else:
                    this_bbox = None

                name_match = re.search(name_pattern, text, re.DOTALL)
                name = name_match.group(1) if name_match else None

                if (
                    not name
                    or not any(str(year) in name for year in self.years)
                    or (
                        self.contains
                        and not any(
                            re.search(x, name.lower())
                            for x in _string_as_list(self.contains)
                        )
                    )
                    or (
                        self.not_contains
                        and any(
                            re.search(x, name.lower())
                            for x in _string_as_list(self.not_contains)
                        )
                    )
                ):
                    continue

                this_tile = {}
                this_tile["name"] = name
                this_tile["bbox"] = this_bbox
                year = name.split(" ")[-1]
                if year not in years:
                    continue

                is_year_or_interval: bool = all(
                    part.isnumeric() and len(part) == 4 for part in year.split("-")
                )
                if is_year_or_interval:
                    this_tile["year"] = year
                else:
                    this_tile["year"] = "9999"

                if this_tile["name"] not in self._tiles:
                    self._tiles[this_tile["name"]] = this_tile

    def _add_dates(self):
        from getpass import getpass
        API = "https://backend-api.klienter-prod-k8s2.norgeibilder.no"
        AUTH = "https://tilecache.norgeibilder.no/token/tilecache"

        USER = input("Enter geoID user to fetch photoDates:")
        if not USER:
            print("Skipping adding photoDates because no USER provided.")
            return
        PASSWORD = getpass("Enter geoID password to fetch photoDates:")
        if not PASSWORD:
            print("Skipping adding photoDates because no USER provided.")
            return

        auth = HTTPBasicAuth(USER, PASSWORD)
        data = {
            "client": "requestip",
            "expiration": "10080",
            "f": "json",
            "referer": "ssb.no",
        }
        with requests.post(AUTH, data=data, auth=auth) as response:
            response.raise_for_status()
            token = response.json()["token"]

        response = requests.post(
            f"{API}/projects",
            headers={"Authorization": f"Bearer {token}"},
            json={
                "projects": [],
                "returnMetadata": True,
                "returnGeometry": False,
            },
            timeout=300,
        )
        response.raise_for_status()

        projects = response.json().get("projects") or []
        for project in projects:
            name = project["projectName"]
            if name not in self._tiles:
                continue
            photo_date = project["metadata"]["photoDate"]
            self._tiles[name]["photoDate"] = photo_date[:10]

    def _add_polygon_masks(self, masks: dict[str, Geometry]) -> None:
        """Add polygon masks to self._tiles."""
        for name, tile in self._tiles.items():
            mask = masks.get(name, None)
            if mask is not None:
                tile["geometry"] = mask
                print("hei mask is not None", name, self._tiles.get(name)["geometry"])

    def _get_norge_i_bilder_polygon_masks(self, years: list[str], verbose: bool):
        from owslib.wms import WebMapService

        if self.json_mode == "append":
            relevant_names: dict[str, str] = {
                name: x["bbox"]
                for name, x in self._tiles.items()
                if x.get("geometry", None) is None
                and x["year"] in years
                and not all(
                    txt in name.lower() for txt in ["sentinel", "skyfri", "mosaikk"]
                )
            }
        else:
            relevant_names: dict[str, str] = {
                name: x["bbox"]
                for name, x in self._tiles.items()
                if not all(
                    txt in name.lower() for txt in ["sentinel", "skyfri", "mosaikk"]
                )
            }

        if not len(relevant_names):
            return {}

        if verbose:
            print(
                f"Loading polygon masks for {len(relevant_names)} tiles from {self.polygon_mask_url}..."
            )

        for i in range(15):
            try:
                wms = WebMapService(
                    self.polygon_mask_url,
                    version="1.3.0",
                    timeout=300,
                    headers={"Accept-Encoding": "identity"},
                )
                break
            except requests.exceptions.HTTPError as e:
                if i == 4:
                    raise e
                if verbose:
                    print(f"Error loading polygon masks: {e}. Retrying...")
            time.sleep(2**i + 1)

        out = {}

        for layer in list(wms.contents):
            title = wms[layer].title

            if title not in relevant_names:
                continue

            if (
                self.json_mode == "append"
                and self._tiles.get(title, {}).get("geometry", None) is not None
            ):
                if verbose:
                    print(f"Skipping {title} because geometry already exists.")
                continue

            if verbose:
                print(f"{title=}")

            bbox = wms[layer].boundingBoxWGS84
            bbox = tuple(to_gdf(bbox, crs=4326).to_crs(25832).total_bounds)

            existing_bbox = relevant_names[title]
            existing_bbox = to_gdf(existing_bbox, crs=4326).to_crs(25832).union_all()
            if not to_shapely(bbox).intersects(existing_bbox):
                continue

            polygon_mask = self._get_single_polygon_mask(
                bbox=bbox, layer=layer, wms=wms, verbose=verbose
            )
            if polygon_mask is not None:
                out[title] = polygon_mask
            # polygon_masks = []
            # polygon_masks.append(self._get_single_polygon_mask(bbox=bbox, layer=layer, wms=wms, verbose=verbose))
            # for cell in make_grid_from_bbox(*bbox, gridsize=10_000, crs=25832).geometry.clip(bbox):
            #     polygon_masks.append(self._get_single_polygon_mask(bbox=cell.bounds, layer=layer, wms=wms, verbose=verbose))
            # out[title] = shapely.union_all([mask for mask in polygon_masks if mask is not None])
        return out

    def get_tiles(self, mask: Any, max_zoom: int = 40) -> list:
        """Get all Norge i bilder tiles intersecting with a mask (bbox or polygon)."""
        if self.json_mode != "read":
            self.load_tiles(years=self.years, verbose=False)

        if not isinstance(mask, (GeoSeries | GeoDataFrame | Geometry)):
            mask = to_shapely(mask)

        if isinstance(self.show, bool):
            show = self.show
        else:
            show = False

        relevant_tiles = self.filter_tiles(mask)
        tile_layers = {
            name: self.wms_class(
                url=self.get_url,
                name=name,
                layers=name,
                format="image/png",  # Tile format
                transparent=True,  # Allow transparency
                version="1.3.0",  # WMS version
                attr="&copy; <a href='https://www.geonorge.no/'>Geonorge</a>",
                show=show,
                max_zoom=max_zoom,
            )
            for name in relevant_tiles
        }

        if not len(tile_layers):
            return tile_layers

        if isinstance(self.show, int) and not isinstance(self.show, bool):
            tile = tile_layers[list(tile_layers)[self.show]]
            tile.show = True
        elif isinstance(self.show, Iterable):
            for i in self.show:
                tile = tile_layers[list(tile_layers)[i]]
                tile.show = True

        return tile_layers

    @staticmethod
    def _get_single_polygon_mask(
        bbox: tuple[float], layer: str, wms, verbose: bool = False
    ) -> GeoSeries:
        from owslib.util import ServiceException
        from PIL import Image

        diffx = bbox[2] - bbox[0]
        diffy = bbox[3] - bbox[1]
        width = int(diffx / 40)
        height = int(diffy / 40)
        if not bbox:
            return
        for i in range(15):
            try:
                img = wms.getmap(
                    layers=[layer],
                    styles=[""],
                    srs="EPSG:25832",
                    bbox=bbox,
                    size=(width, height),
                    format="image/jpeg",
                    transparent=True,
                    bgcolor="#FFFFFF",
                    # timeout=300,
                )
                break
            except (ServiceException, AttributeError) as e:
                if verbose:
                    print(type(e), e)
                return
            except requests.exceptions.HTTPError as e:
                if i == 14:
                    raise e
                if verbose:
                    print(type(e), e)
            time.sleep(2**i + 1)

        arr = np.array(Image.open(BytesIO(img.read())))
        if not np.sum(arr):
            return

        band = Band(np.where(np.any(arr != 0, axis=-1), 1, 0), bounds=bbox, crs=25832)
        polygon = band.to_geopandas()[lambda x: x["value"] == 1].geometry.values
        polygon = make_valid(polygons(get_exterior_ring(polygon)))
        polygon = make_valid(set_precision(polygon, 1))
        polygon = make_valid(simplify(polygon, 100))
        polygon = make_valid(set_precision(polygon, 1))
        polygon = GeoSeries(polygon, crs=25832).to_crs(4326)
        if verbose:
            print(f"Layer name: {layer}")
            print(f"Title: {wms[layer].title}")
            print(f"Bounding box: {wms[layer].boundingBoxWGS84}")
            print(f"polygon: {polygon}")
            print("-" * 40)

        for x in [0, 0.1, 0.001, 1]:
            try:
                return make_valid(polygon.buffer(x).make_valid().union_all())
            except GEOSException as e:
                print(e)
        print(
            "Returned None because could not make valid polygon mask for layer:", layer
        )
        return None

    def filter_tiles(
        self, mask: GeoDataFrame | GeoSeries | Geometry | tuple[float]
    ) -> list[str]:
        """Filter relevant dates with pandas and geopandas because fast."""
        if not self._tiles:
            return []
        df = pd.DataFrame(list(self._tiles.values()))
        filt = (df["name"].notna()) & (
            df["year"].str.contains("|".join([str(year) for year in self.years]))
        )
        if self.contains:
            for x in _string_as_list(self.contains):
                filt &= df["name"].str.contains(x)
        if self.not_contains:
            for x in _string_as_list(self.not_contains):
                filt &= ~df["name"].str.contains(x)
        df = df[filt]
        geoms = np.where(df["geometry"].notna(), df["geometry"], df["bbox"])
        geoms = GeoSeries(geoms)
        assert geoms.index.is_unique
        return list(df.iloc[sfilter(geoms, mask).index]["name"])

    def _load_from_json(self) -> None:
        """Load tiles from json file."""
        with open(self._json_path, encoding="utf-8") as file:
            tiles = json.load(file)
        tiles = [
            {
                key: (
                    value
                    if key not in ["bbox", "geometry"]
                    else shapely.wkt.loads(value)
                )
                for key, value in tile.items()
            }
            for tile in tiles
            if any(str(year) in tile["name"] for year in self.years)
        ]
        self._tiles: dict[str, dict] = {}
        for tile in tiles:
            if (
                tile["name"] not in self._tiles
                or tile.get("geometry", None) is not None
            ) and not all(
                txt in tile["name"].lower() for txt in ["sentinel", "skyfri", "mosaikk"]
            ):
                self._tiles[tile["name"]] = tile

    def _write_to_json(self) -> None:
        """Write tiles to json file self._json_path."""
        try:
            os.remove(self._json_path)
        except FileNotFoundError:
            pass
        with open(self._json_path, "w", encoding="utf-8") as file:
            json.dump(
                [
                    {
                        key: (
                            value if key not in ["bbox", "geometry"] else value.wkt
                        )  # if hasattr(value, "wkt") else None
                        for key, value in tile.items()
                    }
                    for tile in self._tiles.values()
                ],
                file,
                ensure_ascii=False,
            )
        print("Wrote tiles to json file:", self._json_path)


def _get_norge_i_bilder_wmts() -> folium.TileLayer:
    """Returns folium.TileLayer with Norge i bilder-WMTS with valid token."""
    token_url = "https://tilecache.norgeibilder.no/token/tilecache"
    auth = HTTPBasicAuth()
    data = {
        "client": "requestip",
        "expiration": "10080",
        "f": "json",
        "referer": "ssb.no",
    }
    with requests.post(token_url, data=data, auth=auth) as response:
        response.raise_for_status()
        token = response.json()["token"]

    url = (
        "https://tilecache.norgeibilder.no/wmts/webmercator"
        "?SERVICE=WMTS&REQUEST=GetTile&VERSION=1.0.0"
        "&LAYER=Nibcache_web_mercator_v2&STYLE=default"
        "&TILEMATRIXSET=default028mm&FORMAT=image/jpeg"
        "&TILEMATRIX={z}&TILECOL={x}&TILEROW={y}"
        "&token=" + token
    )
    return folium.TileLayer(
        url,
        name="Norge i bilder",
        version="1.0.0",
        layer="",
        style="",
        format="image/jpeg",
        attr="&copy; <a href='https://www.geonorge.no/'>Geonorge</a>",
    )


def _string_as_list(x: str | list[str]) -> list[str] | None:
    """Convert string to list if needed."""
    if not x:
        return None
    return [x] if isinstance(x, str) else list(x)
