import numpy as np
import matplotlib.pyplot as plt








def summarize_variables(ls1, ls2, avg1, avg2):

    sum = 0

    for k in range(len(ls1)):

            xstep = (ls1[k] - avg1)

            ystep = (ls2[k] - avg2)

            sum = sum + (xstep)*(ystep)

    return sum


def make_areas(d, valid, N):

    rows, cols = d.shape

    if N <= 0 or N > rows or N > cols:
        print("Invalid number of regions")
        return

    # Divide up and down
    row_sects = np.array_split(np.arange(rows), N)
    col_sects = np.array_split(np.arange(cols), N)

    # null array
    means = np.full((N, N), np.nan)

    for i in range(N):
        for j in range(N):

            # find the boundaries
            row_start = row_sects[i][0]
            row_end = row_sects[i][-1] + 1

            col_start = col_sects[j][0]
            col_end = col_sects[j][-1] + 1

            # get the region
            region = d[row_start:row_end, col_start:col_end]

            # get is valid parts
            region_valid = valid[row_start:row_end, col_start:col_end]

            # Collect only valid values
            valid_values = region[region_valid]

            if len(valid_values) > 0:
                means[i, j] = np.mean(valid_values)
    return means


def covariance(nvdi, temp):

    valid = np.isfinite(nvdi) & np.isfinite(temp) 

    ls1 = nvdi[valid]
    ls2 = temp[valid]


    xtotal = 0

    ytotal = 0

#   The total number of pairs = N

    pairs = len(ls2)

    if pairs < 2:
        return np.nan, pairs

    for i in range(len(ls1)):

        xtotal = xtotal + ls1[i]

#   Count from 1 to N, each # = b

#   make a variable ytotal = 0

    for j in range(len(ls2)):

        ytotal = ytotal + ls2[j]

    sum = 0

    xavg = xtotal/pairs

    yavg = ytotal/pairs

    sum = summarize_variables(ls1,ls2,xavg,yavg)

    covariance = sum/(pairs-1)

    return covariance, pairs


def main(nvdi, temp, N):

    if nvdi.shape != temp.shape:
        print("Arrays must have matching dimensions")
        return

    # Both measurements must be valid at the same pixel
    valid = np.isfinite(nvdi) & np.isfinite(temp)

    # Calculate regional means
    nvdi_area = make_areas(nvdi, valid, N)
    temp_area = make_areas(temp, valid, N)

    if nvdi_area == None or temp_area == None:
        return

    # Calculate covariance
    cov, pairs = covariance(nvdi_area, temp_area)

    # Select valid pairs for scatter plot
    next_valid = np.isfinite(nvdi_area) & np.isfinite(temp_area)

    x = nvdi_area[next_valid]
    y = temp_area[next_valid]

    
    plt.scatter(x, y)

    plt.xlabel("Regional Mean NDVI")
    plt.ylabel("Regional Mean Surface Temp (F)")
    plt.title("NDVI vs Surface Temp")

    plt.show()

    print("Valid region pairs:", pairs)
    print("Sample covariance:", cov)

    if np.isnan(cov):
        print("Insufficient valid pairs to explain covariance.")
    elif cov > 0:
        print("Positive covariance: higher NDVI tends to correspond with higher temperatures.")
    elif cov < 0:
        print("Negative covariance: higher NDVI tends to correspond with lower temperatures.")
    else:
        print("Zero covariance: no linear association.")

    return nvdi_area, temp_area, cov 




#   2. Go to the next group       
