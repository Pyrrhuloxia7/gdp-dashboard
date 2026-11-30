import rasterio
import numpy as np
def readimage(filename):
    dataset = rasterio.open(filename)
    nir = np.array(dataset.read(1))
    red = np.array(dataset.read(2))
    green = np.array(dataset.read(3))
    blue = np.array(dataset.read(4))
    surftemp = np.array(dataset.read(5))
    return nir, red, green, blue, surftemp