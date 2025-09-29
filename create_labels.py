import json

# Replace these with your actual classes used during training
class_labels = {0: "cat", 1: "cheetah", 2: "cow", 3: "dog", 4: "elephant",  5: "horse", 6: "leopard", 7: "lion", 8:"sheep",9:"squarel",10:"tiger"}

# Save to JSON file
with open("class_labels.json", "w") as f:
    json.dump(class_labels, f)
