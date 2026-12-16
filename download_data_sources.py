#!/usr/bin/env python
"""Print official source entry points described in the manuscript.

Automatic scraping is intentionally not hard-coded because the paper does not
specify exact source files/versions and several portals have changing layouts.
"""
SOURCES = {
 "CNASC": {
   "NDRC": "https://www.ndrc.gov.cn/fggz/nyncjj/",
   "MARA": "http://www.moa.gov.cn/",
   "USDA_ERS_crosscheck": "https://www.ers.usda.gov/data-products/china-agricultural-and-economic-data/",
 },
 "GFMD": {
   "FAOSTAT": "https://www.fao.org/faostat/",
   "ERA5": "https://cds.climate.copernicus.eu/",
   "GIEWS": "https://www.fao.org/giews/",
 }
}
if __name__ == "__main__":
    for ds, items in SOURCES.items():
        print(f"[{ds}]")
        for k,v in items.items(): print(f"  {k}: {v}")
