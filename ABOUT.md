# SNIa or SNIax... what does photometry say? [AST424-Project]
SNe-Iax Classification using Simulated Lightcurve Data from the PLAsTiCC Dataset.  
AST424H1, Oct. 2026 - Dec. 2026, Adam Cruz, Luna Sarrazin, Yibo Zhang. 
No AI was used in the drafting of this document.

## Preamble
This project analyzes lightcurves from a variety of simulated Type Ia (SNIa) and Type Iax (SNIax) supernovae, and attempts to determine notable features which allow the distinction of both classes.

This analysis is performed on data from the PLAsTiCC Dataset ([P. Modelers](https://zenodo.org/records/2539456) [2019](https://zenodo.org/records/2539456)), which contains simulated photometric data for a variety of transients, including SNIa and SNIax. While this dataset was primarily developed for a classification competition, we decide to use it because of its extensive volume of data: we limit our analysis to objects with photometric redshift (z) less than 0.2, and still have near 80,000 SNIa and over 8,000 SNIax! This gives us ample room to develop a strong understanding of the properties of both object classes' lightcurves.

[K. Boone](https://doi.org/10.3847/1538-3881/ab5182) ([2019](https://doi.org/10.3847/1538-3881/ab5182)) is a staple example of an analysis performed on the PLAsTiCC dataset in an attempt to classify all categories of objects. While the classifier from this article performs particularly well on more common types of objects (with over 80% correct classification for nearly all classes), it falls short of a strong method to categorize SNIax, with only 42% of them correctly classified as such! Over 27% of the misclassified SNIax were actually classified as SNIa, demonstrating how distinguishing the two classes might need a closer and focused scope.

## What _are_ SNIax?
Type Iax supernovae (SNIax), or SN2002cx-like supernovae, are a subclass of Type Ia supernovae (SNIa), which have a few peculiarities calling for the separate subclassification. 

The first SNIax, SN 2002cx, was discovered by [Li et al.](https://doi.org/10.1086/374200) ([2003](https://doi.org/10.1086/374200)), when it was considered the "most peculiar known Type Ia supernova", as it had abnormally low luminosity and expansion velocities (about half that of usual SNIa!), and showed never-before-seen spectroscopy.

Future work would also find similar supernovae, which led to their classification as "SN2002cx-like". The term "Type Iax" became more popular over the years, as these objects were found to be the most common peculiar subclass of SNIa, at an occurrence rate between 5% and 30% that of regular SNIa. With that in mind however, we have only observed very few since their discovery, with just over 60 recorded cases! This also means that the physics behind them is not particularly well understood quite yet, and that there is no fixed model to explain them and their properties.

Another (really!) cool thing about SNIax is that they can leave a couple things behind after their explosion: [McCully et al.](https://doi.org/10.1038/nature13615) ([2014](https://doi.org/10.1038/nature13615)) discuss observations of SN 2012Z, a confirmed SNIax, and how the supernova seems to have left a white dwarf progenitor system! This means that after the (huge) explosion of a supernova, we might be able to see a star still right where the explosion happened after it did! Isn't that awesome??

## So what do we look at?
A lightcurve is a timestream of photometric data of a specific object. Pretty much, we look at how bright something is over time. Depending on the object, we expect this lightcurve to have specific properties, primarily in what values it reaches and when. 

We decide to have a look at a couple features which we thought could be noticeably different between the two classes based on our research and understanding of SNIax. These are as follows:

- Peak magnitude
- Second peak detection
- SALT2 lightcurve fitting parameters
- Rise time
- Decline rate

We quickly go over why we decided to have a look at each one.

Peak magnitude is an expected key difference between SNIa and SNIax, with SNIax being significantly dimmer than SNIa. \
Because of the physics behind the explosion of SNIa (which we don't cover here for the sake of brevity), the lightcurve has a second post-maximum peak, which is not present in SNIax because of their less important explosion. \
One of the main methods of analyzing individual lightcurves is to fit a line through them. SALT2 [J. Guy et al.](https://doi.org/10.1051/0004-6361:20066930) ([2007](https://doi.org/10.1051/0004-6361:20066930)) is the main model for SNIa lightcurves. It takes in multiple parameters which we can estimate for each supernova sample, and compare between the two classes. \
We define rise time as the amount of time between the start of the explosion and the peak. While typical definitions are based on spectroscopic properties, we do not have access to this data but can still compare our results to findings. [M. R. Magee et al.](https://doi.org/10.1093/mnras/staf1675) ([2025](https://doi.org/10.1093/mnras/staf1675)) reports a systematically lower rise time in SNIax than SNIa, which is consistent with previous findings. \
Decline rate is also expected to be a difference between the two classes, with up to 0.6mag difference in the Δm15 of SNIa and SNIax and SNIax generally having the larger decline rate ([S. W. Jha](https://doi.org/10.1007/978-3-319-21846-5_42) [2017](https://doi.org/10.1007/978-3-319-21846-5_42)). 

## The code for all of this
All in this repo! Steps to run everything is in [the README](README.md) :)