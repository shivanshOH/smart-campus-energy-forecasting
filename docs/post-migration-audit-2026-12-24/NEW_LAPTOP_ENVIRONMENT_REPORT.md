# New laptop environment report

| Area | Local evidence |
| --- | --- |
| Machine and Windows | ASUS TUF Gaming F15 FX507ZV4, x64. Home Single Language (`CoreSingleLanguage`), build 26300.10253, registry display version 26H2. The Windows 10 ProductName registry string is inconsistent with the installed build and is retained as a registry observation; the build is authoritative here. |
| CPU | Intel Core i7-12700H. 20 logical processors observed. This SKU has a nominal 14 physical cores (6 P and 8 E); independent topology query via CIM was denied. |
| RAM | OS-visible total 16,788,766,720 bytes, about 15.64 GiB on a 16 GB class machine. Free memory at the sample was about 3.01 GiB. Physical DIMM inventory was unavailable through CIM. |
| Storage | Fixed drives, free / total in GiB rounded to one decimal: C: 110.2 / 449.2, D: 99.2 / 488.3, F: 121.2 / 443.2. |
| Graphics | Intel Iris Xe integrated. NVIDIA GeForce RTX 4060 Laptop GPU, 8,188 MiB VRAM, driver 617.14. |
| CUDA | NVIDIA driver reports CUDA 13.4 compatibility. No nvcc on PATH. Copied Torch is 2.15.0+cpu, with cuda=None in version.py. Functional CUDA runtime and toolkit availability remain unverified. |
| Python | No usable standalone python or py resolved on PATH or at the inspected standard/registered install locations. The copied launcher is present and fails even for a version request. |
| Node and npm | Node v26.13.0 and npm 11.20.0 via npm.cmd. |
| Git | 2.45.1.windows.1 by absolute path, absent from this shell's PATH. Repository ownership check blocks status under this sandbox account. |
| WSL | System32 wsl.exe is present. Distribution enumeration returned Access is denied, `Wsl/EnumerateDistros/Service/E_ACCESSDENIED`. Installed/enabled distributions remain unverified. |

## Python migration

`.venv/Scripts/python.exe` reports `No Python at '"C:\Users\DELL\AppData\Local\Programs\Python\Python312\python.exe'`. Its config pins CPython 3.12.10, created under `E:\major\.venv`. The copied editable-install .pth has `E:\major\src` and direct_url.json has `file:///E:/major`. The interpreter and editable install both require fresh setup. Keep this copied environment as an evidence directory.

| Package | Copied version evidence |
| --- | --- |
| NumPy | 2.5.5 |
| pandas | 2.2.3 |
| SciPy | 1.18.1 |
| scikit-learn | 1.10.0 |
| LightGBM | 4.7.0 |
| PyTorch | 2.15.0+cpu |
| SHAP | 0.54.1 |
| FastAPI | 0.168.4 |
| SQLAlchemy | 2.1.10 |
| pytest | 8.4.2 |
| Ruff | 0.17.8 |

All 11 distributions have metadata and matching sizes for the checked non-bytecode RECORD entries. Their imports and native DLL loading remain unverified. No unconditional dependency-name gap was found in the copied METADATA scan; environment markers, version resolution and imports still need `pip check` and smoke tests in a new environment. Hatchling is required for builds and has no installed metadata in the copy. The historical wheelhouse contains 21 wheels and prior logs report missing Hatchling for the offline editable install. The project declares Python >=3.11 and some copied distributions require >=3.12. Python 3.12 x64 is the proposed first baseline. pyproject.toml has ranged dependencies and dev/research extras; requirements.txt wraps the editable dev install and the workspace has no Python lockfile.

## Frontend migration

Lockfile v3 agrees with package.json for all 15 direct dependencies, and their installed package metadata matches. The lock contains 252 package entries plus the root. 208 installed entries were found, with no missing or version-mismatched package after filtering explicit OS/CPU-incompatible entries. Node 26.13.0 satisfies the checked Vite, jsdom and Vitest engine constraints. The copied dist index, JS and CSS are present. Native tooling and a fresh local build remain unverified. [Software status](POST_MIGRATION_SOFTWARE_STATUS.md)
