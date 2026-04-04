# Capstone PINN

The database for my entire PINN Model for my capstone.

Hybrid PINN Model that takes in data and tries to learn physics constraints from it to create a proper Xyce behavioral model. The model is supposed to only model the first peak, since some experiments show oscillations.

Before running, make sure to setup the environment
<Add this later>

To run the model, do the following commands:
python3 train_pinn.py shot<experiment number>
python3 mainsystem.py shot<experiment number>

The main issue right now is scaling. The model is able to predict that a peak happens, but is unable to scale the peak properly, which is why in currentsource.py, there is a scaling factor. This factor should not be here, and is only temporary before fixing the issue.

Currently it only works on 4 datasets (27271, 27290, 27291, and 27294). Other datasets had some issues to them: too many datapoints (think more than 100k), very random and noisy, and unclear pulse. I found these 4 to be the most predictable.

Computationally, this model will need something more powerful than my current machine (PyTorch only works with my CPU).

The plan is to have the model train and produce a set of valid physics-based parameters through .pt files. Then, I'll implement some sort of statistical model that will use per shot PINN results (the .pt files) as a base calibration to learn how the PINN parameters vary across conditions. Can also add in a validation method, where the stat model starts from a different calibration and sees if it can "wiggle" its way to the same result as the initial learning.

