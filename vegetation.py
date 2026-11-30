from readimage import readimage
import numpy as np
import matplotlib.pyplot as plt



def reflectance(filename):
    """Takes data bands, identifies missing pixels, and converts red and near-ir data from stored value to surface reflectance"""
    nir, r, g, b, temp = readimage(filename)
    Rnir = []
    for i in range(len(nir)):
        Rnirlist = []
        for j in range(len(nir[0])):
            if np.ma.is_masked(nir[i][j]) or np.isnan(nir[i][j]) or nir[i][j] == 0:
                Rnirlist.append(np.nan)            
            else:
                val = 0.0000275*float(nir[i][j]) - 0.2
                Rnirlist.append(np.nan if val < 0 else val)
        Rnir.append(Rnirlist)       
    
    Rr = []
    for i in range(len(r)):
        Rrlist = []
        for j in range(len(r[0])):
            val = 0.0000275*r[i][j] - 0.2
            if np.ma.is_masked(r[i][j]) or np.isnan(r[i][j]) or r[i][j] == 0:
                Rrlist.append(np.nan)
            else:
                val = 0.0000275 * float(r[i][j]) - 0.2
                Rrlist.append(np.nan if val < 0 else val)
        Rr.append(Rrlist)
    return Rnir, Rr

# def reflectancetake2(filename):
#     nir, r, g, b, temp = readimage(filename)
#     nirarray = np.array(nir)
#     rarray = np.array(r)
#     rnir = nirarray*0.0000275 - 0.2
#     for i in range(len(rnir)):
#         for j in range(len(rnir[0])):
#             if rnir[i][j] <0:
#                 rnir[i][j] = np.nan
#     rr = rarray*0.0000275 - 0.2
#     return rnir, rr

def get_ndvi(filename):
    """Takes reflectance data for nir and r and returns an array of NDVI values"""
    nir, r = reflectance(filename)
    ndvi = []
    for i in range(len(nir)):
        ndvilist = []
        for j in range(len(nir[0])):
            if np.isnan(nir[i][j]) or np.isnan(r[i][j]) or (nir[i][j] + r[i][j]) == 0:
                ndvilist.append(np.nan)
            else:
                ndvilist.append((nir[i][j] - r[i][j]) / (nir[i][j] + r[i][j]))
        ndvi.append(ndvilist)
    ndviarray = np.array(ndvi)
    return ndviarray

# def get_colors(filename):
#     """Converts NDVI values into an array of viridis colors"""
#     ndvi = get_ndvi(filename)
#     viridis = mpl.colormaps['viridis'].resampled(25)
#     colors = []
#     for i in range(len(ndvi)):
#         colorslist = []
#         for j in range(len(ndvi[0])):
#             if ndvi[i][j] == np.nan:
#                 colorslist.append(np.nan)
#             else:
#                 colorslist.append(viridis(ndvi[i][j]))
#         colors.append(colorslist)
#     colorsarray = np.array(colors)
#     return colorsarray

def colormap(filename):
    """Generates a colormap of NDVI values for a given satellite image file"""
    ndvi = get_ndvi(filename)
    # print("NaN count:", np.isnan(ndvi).sum(), "Min:", np.nanmin(ndvi), "Max:", np.nanmax(ndvi))
    #cmap = plt.get_cmap('viridis').with_extremes(bad = "white")
    cmap = plt.get_cmap('viridis').copy()
    cmap.set_bad(color = "white")
    fig, ax = plt.subplots()
    ax.set_xlabel("pixel column")
    ax.set_ylabel("pixel row")
    ax.set_title("NDVI in Durham, NC, Summer 2024")
    im = ax.imshow(ndvi, cmap=cmap, vmin=0.0, vmax=1.0, interpolation='none')
    fig.colorbar(im, ax=ax)
    plt.show()

def calc_NDVI_percent(filename):
    """Takes NDVI array and calculates the percent of pixels with an NDVI greater than or equal to 0.2"""
    ndviarray = get_ndvi(filename)
    veg = 0
    total = 0
    for i in range(len(ndviarray)):
        for j in range(len(ndviarray[0])):
            if not np.isnan(ndviarray[i][j]):
                total += 1
                if ndviarray[i][j] >= 0.2:
                    veg += 1
    percentveg = (veg/total)*100
    return percentveg, total

def main():
    colormap("durham_summer24.tif")
    calc_NDVI_percent("durham_summer24.tif")

if __name__ == "__main__":
    main()
    


