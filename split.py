import splitfolders

input_folder = "datasets/full"   # this folder must contain all class subfolders
output_folder = "datasets"

splitfolders.ratio(input_folder, output=output_folder, seed=42, ratio=(.8, .2))
