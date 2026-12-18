# SNIa or SNIax... what does photometry say? [AST424-Project]
SNe-Iax Classification using Simulated Lightcurve Data from the PLAsTiCC Dataset.  
AST424H1, Oct. 2026 - Dec. 2026, Adam Cruz, Luna Sarrazin, Yibo Zhang. 
No AI was used in the drafting of this document.

## How-to

### 0. About this project

This project looks at simulated SNIa and SNIax lightcurve data from the PLAsTiCC dataset, and whether features we identify in these lightcurves can be used to classify the two types of supernovae separately. Features are analyzed separately, and combined into a machine learning classifier using a Sci-Kit Learn implementation, resulting in above 80% and 66% classification success for SNIa and SNIax respectively on even training dataset sizes. 

This README focuses on getting the code running. Check [the ABOUT](ABOUT.md) for more details on what this project is all about!

### 1. Installing dependencies

Here's a (slightly long) `pip` prompt to get every library you need. We require that specific version of `numpy` for compatibility reasons with `lsdb`.

```
pip install -q lsdb huggingface_hub numpy==2.0.0 scipy pandas matplotlib nested-pandas statsmodels scikit-learn astropy sncosmo 
```

### 2. Getting data
All data is retrieved from the MultiModal Universe copy of the PLAsTiCC data on [HuggingFace](https://huggingface.co/datasets/UniverseTBD/mmu_plasticc). This is done using the lsdb package. Only the smaller, 1000 and 2000 sample size files, are included in the repository. Other sizes are not included in the repo because of the HUGE size of the dataset. To obtain any other sample sizes, the database is queried and the returned data saved to a Pickle file that is used everywhere else in our scripts.

To save data locally, run `data/data_ops.py`. The script is terminal interactive, and will just ask for the seed for random sampling and the size of the sample to take (this sample size will be the same for both SNIa and SNIax). The script takes a while to run (15mins on a decently beefy plugged in laptop on a good day) and requires a _bunch_ of available disk space. **Make sure you have at least ~10GB available disk space before running the script.** Otherwise, you can also use `data/data_spl.py` for a variety of sample sizes by changing the `SPL_SIZES` global array. It has similar requirements to `data_ops`.

In both cases, the data is then saved in the `data` directory in separate files, and you're all set!

### 3. Running the scripts
To run the scripts, set the right path to the `.pkl` files in each of the scripts you would like to run.

The files in the `processing` directory are all the Python scripts for machine learning classification (`ml.py`) feature analysis (others). `filters.py` is a constants file used in other scripts for easier access to common values.

All the values to set for `ml.py` are the globals in the first few lines of the script. For all other files, the only thing to change is the path and filename of the `.pkl` files used in the `__main__` blocks.