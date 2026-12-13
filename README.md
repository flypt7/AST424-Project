# SNIa or SNIax... what does photometry say? [AST424-Project]
SNe-Iax Classification using Simulated Lightcurve Data from the PLAsTiCC Dataset.  
AST424H1, Oct. 2026 - Dec. 2026, Adam Cruz, Luna Sarrazin, Yibo Zhang. 

## How-to

### 1. Installing dependencies

Hopefully at some point all dependencies will be beautifully written in `deps.sh` if that's useful, but for now here's a list of the `pip` prompts to get everything you need.

```
pip install -q lsdb huggingface_hub
pip install numpy==2.0.0
pip install scipy
pip install matplotlib
pip install nested-pandas
pip install astropy
pip install sncosmo
```

### 2. Getting data
All data is retrieved from the MultiModal Universe copy of the PLAsTiCC data on [HuggingFace](https://huggingface.co/datasets/UniverseTBD/mmu_plasticc). This is done using the lsdb package. This is not included in the repo because of the HUGE size of the dataset. Instead, the database is queried and saved to a Pickle file that can be used everywhere else in our scripts.

To save data locally, run `data/data_ops.py` (I promise this will have a better name eventually). The script is terminal interactive, and will just ask for the seed for random sampling and the size of the sample to take (this sample size will be the same for both SNIa and SNIax). The script takes a while to run (15mins on a decently beefy plugged in laptop on a good day) and requires a _bunch_ of available disk space. **Make sure you have at least ~10GB available disk space before running the script.**

The data is then saved in the `data` directory in separate files (with hopefully all needed info about the sample in the title), and you're all set!

### 3. Running the scripts
The scripts are almost ready to run as-is. You simply need to set the right path to the `.pkl` files. The scripts should then run just fine.