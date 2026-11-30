![alt text](https://github.com/sriram-lab/CFRpy/blob/master/CFRpy_logo.png?raw=true)

# CFRpy
The Python implementation of CFR (Constrain Flux Regulation).

[![license badge](https://img.shields.io/badge/License-GNU%20GPL-blue)](https://github.com/sriram-lab/CFRpy/blob/master/LICENSE)
[![DOI badge](https://badgen.net/badge/DOI/10.1016%2Fj.xpro.2026.104373%2F/blue)](https://doi.org/10.1016/j.xpro.2026.104373)

# Summary
This GitHub repository contains all code files to run constrain flux regulation (CFR) methods in Python. See the SCOOTI publication for additional details:  
  
Lin, D. W., Teixeira, C., Chung, C., Roy, S. S., Ghosh, A., & Chandrasekaran, S. (2026). Protocol for single-cell optimization objective and trade-off inference. STAR protocols, 7(1). https://doi.org/10.1016/j.xpro.2026.104373   

# Installation
```bash
pip install -r requirements.txt
```

# Repository structure
```
CFRpy
├───archived/                   [archived files]
├───data/                       [data files]
├───gems/                       [genome-scale metabolic model files]
├───matlab/                     [MATLAB package files]
│   CFRpy_logo.png              
│   LICENSE
│   README.md
|   batch_input_preprocess.py   [Python script to batch process given a data directory]
│   cfr_comparison.mlx          [MATLAB livescript to generate sample outputs]
│   cfr_suite.py                [Python script of CFR methods]
│   cfr_test_run.ipynb          [Jupyter notebook to test CFR methods]
│   explore.ipynb               [Jupyter notebook to explore COBRA and CFR methods]
│   requirements.txt            [Python package dependencies]
│   tmp_out.mat                 [MATLAB workspace variables from cfr_comparison.mlx]
```

# License
Released via GPL GNU License  
&copy; 2026 The Regents of the University of Michigan  
Chandrasekaran Research Group - https://systemsbiologylab.org/  
Contact: csriram@umich.edu  
