import numpy as np
from pathlib import Path
from paths import ROUND1_PATH,ROUND2_PATH,ROUND3_PATH
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
ROUND1_PATH_W= DATA_DIR / "round1_params_july_n_minus_2.npy"
ROUND2_PATH_W= DATA_DIR / "round2_params_july_n_minus_2.npy"
ROUND3_PATH_W= DATA_DIR / "round3_params_july_n_minus_2.npy"
src = np.load(ROUND1_PATH_W, mmap_mode="r")
dst = np.lib.format.open_memmap(ROUND1_PATH, mode="w+", dtype=src.dtype, shape=src.shape)
step = 10_000_000
for start in range(0, len(src), step):
    dst[start:start + step] = src[start:start + step]
    dst[start:start + step, 1] += 2
dst.flush()
for start in range(0, len(src), step):
    assert np.array_equal(src[start:start + step,0],dst[start:start + step,0]),"Ballance is incorrect"
    assert np.array_equal(src[start:start + step,1]+2,dst[start:start + step,1]),"Change is incorrect"
    assert np.array_equal(src[start:start + step,2],dst[start:start + step,2]),"long window is incorrect"
    assert np.array_equal(src[start:start + step,3],dst[start:start + step,3]),"short window is incorrect"
    assert np.array_equal(src[start:start + step,4],dst[start:start + step,4]),"bar window is incorrect"
    assert np.array_equal(src[start:start + step,5],dst[start:start + step,5]),"stop window is incorrect"
    assert np.array_equal(src[start:start + step,6],dst[start:start + step ,6]),"take window is incorrect"
    assert np.array_equal(src[start:start + step,7],dst[start:start + step,7]),"lev window is incorrect"

round2_params = np.load(ROUND2_PATH_W)

round2_params[:,1]=round2_params[:,1]+2

np.save(ROUND2_PATH,round2_params)
round2_params_o=np.load(ROUND2_PATH_W)
assert np.array_equal(round2_params_o[:,0],round2_params[:,0]),"Ballance is incorrect"
assert np.array_equal(round2_params_o[:,1]+2,round2_params[:,1]),"Change is incorrect"
assert np.array_equal(round2_params_o[:,2],round2_params[:,2]),"long window is incorrect"
assert np.array_equal(round2_params_o[:,3],round2_params[:,3]),"short window is incorrect"
assert np.array_equal(round2_params_o[:,4],round2_params[:,4]),"bar window is incorrect"
assert np.array_equal(round2_params_o[:,5],round2_params[:,5]),"stop window is incorrect"
assert np.array_equal(round2_params_o[:,6],round2_params[:,6]),"take window is incorrect"
assert np.array_equal(round2_params_o[:,7],round2_params[:,7]),"lev window is incorrect"
round3_params = np.load(ROUND3_PATH_W)

round3_params[:,1]=round3_params[:,1]+2

np.save(ROUND3_PATH,round3_params)
round3_params_o=np.load(ROUND3_PATH_W)
assert np.array_equal(round3_params_o[:,0],round3_params[:,0]),"Ballance is incorrect"
assert np.array_equal(round3_params_o[:,1]+2,round3_params[:,1]),"Change is incorrect"
assert np.array_equal(round3_params_o[:,2],round3_params[:,2]),"long window is incorrect"
assert np.array_equal(round3_params_o[:,3],round3_params[:,3]),"short window is incorrect"
assert np.array_equal(round3_params_o[:,4],round3_params[:,4]),"bar window is incorrect"
assert np.array_equal(round3_params_o[:,5],round3_params[:,5]),"stop window is incorrect"
assert np.array_equal(round3_params_o[:,6],round3_params[:,6]),"take window is incorrect"
assert np.array_equal(round3_params_o[:,7],round3_params[:,7]),"lev window is incorrect"
