from readimage import readimage
import rasterio 
import numpy as np
import matplotlib.pyplot as plt
from readimage import readimage

def new_bands(file):
    nir, r, g, b, surftemp = readimage(file)

    # Stack RGB channels
    rgb = np.dstack((r, g, b)).astype(float)

    # Identify invalid pixels
    valid = np.all(rgb != 0, axis=2)

    # Replace invalid pixels with NaN
    rgb[~valid] = np.nan

    # Stretch each channel independently
    for i in range(3):
        channel = rgb[:, :, i]

        # Calculate percentiles while ignoring NaN
        low = np.nanpercentile(channel, 2)
        high = np.nanpercentile(channel, 98)

        if high > low:
            rgb[:, :, i] = (channel - low) * 255 / (high - low)
        else:
            rgb[:, :, i] = 0

    # Clip values
    rgb = np.clip(rgb, 0, 255)


    # Convert to uint8
    rgb = np.nan_to_num(rgb).astype(np.uint8)

    # Display image, with invalid pixels shown distinctly
    plt.imshow(rgb)
    plt.show()

new_bands("durham_summer24.tif")