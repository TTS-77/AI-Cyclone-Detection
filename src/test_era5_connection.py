
import xarray as xr
from getpass import getpass

print("Connecting to ECMWF ERA5...")

# Enter your existing CDS API key securely
cds_key = getpass("Enter your CDS API key: ")

GEO_ERA5_URL = (
    "https://arco.datastores.ecmwf.int/"
    "cadl-arco-geo-002/arco/"
    "reanalysis_era5_single_levels/sfc/"
    "geoChunked.zarr"
)

try:
    era5_geo = xr.open_zarr(
        GEO_ERA5_URL,
        consolidated=True,
        storage_options={
            "headers": {
                "Authorization": f"Bearer {cds_key}"
            }
        }
    )

    print("\nERA5 CONNECTION SUCCESSFUL!")

    print("\nAvailable variables:")
    print(list(era5_geo.data_vars))

    print("\nAvailable coordinates:")
    print(list(era5_geo.coords))

except Exception as e:
    print("\nERA5 CONNECTION FAILED!")
    print(type(e).__name__, str(e))
