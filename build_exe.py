import PyInstaller.__main__
import os

# 打包测线拆分程序
PyInstaller.__main__.run([
    './sources/utlsFunc_split.py',
    '--name=tem1d_split',
    '--onefile',
    '--console',
    '--hidden-import=numpy',
    '--hidden-import=pandas',
    '--hidden-import=matplotlib',
    '--hidden-import=scipy',
])

PyInstaller.__main__.run([
    './sources/utlsFunc_fig.py',
    '--name=tem1d_figExample',
    '--onefile',
    '--console',
    '--hidden-import=numpy',
    '--hidden-import=pandas',
    '--hidden-import=matplotlib',
    '--hidden-import=scipy',
])



"""utlsFunc_inv 单独打包
pyinstaller --onefile --console --name=utlsFunc_inv --hidden-import=libdlf --hidden-import=simpeg --hidden-import=multiprocessing --hidden-import=multiprocessing.pool --hidden-import=multiprocessing.util --add-data="C:\miniconda3\Lib\site-packages\libdlf\lib\Hankel\*.npz;libdlf\lib\Hankel" --add-data="C:\miniconda3\Lib\site-packages\libdlf\lib\Fourier\*.npz;libdlf\lib\Fourier" utlsFunc_inv.py
"""