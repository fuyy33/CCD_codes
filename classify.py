
#%%
from sklearnex import patch_sklearn
patch_sklearn()
import numpy as np
import os, re, yaml, time
import rasterio
import multiprocessing as mp
from sklearn.ensemble import RandomForestClassifier
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix
import gc
#%%
def gtiffref(file):
    with rasterio.open(file) as ds:
        ref = {
            "width": ds.width,
            "height": ds.height,
            "count": ds.count,
            "dtype": ds.dtypes[0],
            "transform": ds.transform,
            "crs": ds.crs,
        }
    return ref

def readgtiff(file, bands=False):
    if bands is False:
        with rasterio.open(file) as ds:
            data = ds.read()
        return data, gtiffref(file)
    else:
        with rasterio.open(file) as ds:
            data = ds.read(bands)
        return data, gtiffref(file)

def writegtiff(file, data, ref, compress="DEFLATE", bigtiff=False, nthread=None):
    ref["count"] = data.shape[0]
    ref["dtype"] = data.dtype
    if compress is not None: ref["compress"] = compress; ref["tiled"] = True
    if bigtiff: ref["BIGTIFF"] = "YES"
    if nthread is not None: ref["NUM_THREADS"] = nthread
    with rasterio.open(file, "w", driver="GTiff", **ref) as ds:
        ds.write(data)
    return 0

def classify_train(X, y):
    rf_model = RandomForestClassifier(
        n_estimators=500,
        random_state=999
    )
    rf_model.fit(X, y)
    return rf_model

#%%
inon = 0
isrice = 1
imaize = 2
#%%
place = "Heilongjiang"
print(place)
band = "swir1"
composite1 = range(97, 297+8, 8)
comp_str1 = f"{composite1[0]}_{composite1.step}_{composite1[-1]}_day"
bands1 = composite1
ibands = [(i - 1) // 8 for i in composite1]
outtype = "prob" 
# outtype = "classified" 
outpath = " "  
version = "1"
yrs = range(2001,2024+1)

#%%
def read_curve(file, cover):
    sample_path = " "  
    sample_curve = pd.read_excel(os.path.join(
        sample_path, file
    ))
    sample_curve["class"] = cover
    return sample_curve

for yr in yrs:
    print(yr)
    curve1_0 = read_curve(f"{place}-{yr}_swir1-{comp_str1}-other.xlsx", inon)
    curve1_1 = read_curve(f"{place}-{yr}_swir1-{comp_str1}-single_rice.xlsx", isrice)
    curve1_2 = read_curve(f"{place}-{yr}_swir1-{comp_str1}-maize.xlsx", imaize)

    curve1 = pd.concat([curve1_0, curve1_1, curve1_2], ignore_index=True)  
    del curve1_0, curve1_1, curve1_2

    y = np.uint8(curve1["class"].to_numpy())
    X = np.uint16(curve1[bands1].to_numpy())
    del curve1
    valid = np.any(X != 0, axis=1)
    X = X[valid, :]; y = y[valid]
    trained = classify_train(X, y)

    def get_predicted(batch):
        return trained.predict(batch)

    def get_prob(batch):
        return trained.predict_proba(batch)[:, [isrice, imaize]]

    outfile = f"{outpath}/{outtype}-{place}-SM-{yr}-v{version}.tif" 
    if os.path.isfile(outfile): continue
    tif_path = f"/{place}"  
    os.chdir(tif_path)
    data, ref = readgtiff(f"{place}-{yr}_swir1-{comp_str1}-WGS84.tif") 
    
    map_path = f"/{place}"  
    os.chdir(map_path)
    mask, ref = readgtiff(f"China-{place}-crops-{yr}-WGS84-V1.tif") 

    valid = mask[0, :, :] == 0  
    # valid = mask[0, :, :] == 7 

    index = np.where(valid)
    validnum = index[0].size
    data = data[:, index[0], index[1]]

    bsize = 500_000
    batches = [data[:, i*bsize:min(validnum, (i+1)*bsize)].T for i in range(validnum // bsize + 1)]

    pools = mp.Pool(60)
    predicted = pools.map(get_prob if outtype == "prob" else get_predicted, batches)
    del batches, data
    pools.close()
    pools.join()

    if outtype == "prob":
        predicted = np.vstack(predicted).T
        classified = np.zeros([2] + list(valid.shape), dtype=np.float32)
        classified[:, index[0], index[1]] = predicted
        writegtiff(outfile, classified, ref, nthread=40)
    else:
        predicted = np.hstack(predicted)
        classified = np.uint8(valid)
        classified[index[0], index[1]] = predicted
        writegtiff(outfile, classified[np.newaxis, :, :], ref, nthread=40)
    # del predicted
    # gc.collection()
    del classified, valid, index

#%%
if outtype == "prob": 
    def recognize(yr):
        print(yr)
        outfile = f"{outpath}/classified-{place}-SM-{yr}-v{version}.tif"  
        probfile = f"{outpath}/prob-{place}-SM-{yr}-v{version}.tif"  
        single_area = yaml.safe_load(open("/single_rice_supplementary_area.yaml"))[place][yr] 
        maize_area = yaml.safe_load(open("/maize_supplementary_area.yaml"))[place][yr]
        status = os.system(
            "julia /classifiy_probability.jl " +
            f"{probfile} {single_area} {maize_area} WGS84 {outfile}" 
        )
        return status

    pools = mp.Pool(min(len(yrs), 2))
    status = pools.map(recognize, yrs)
    pools.close()
    pools.join()
