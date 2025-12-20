

import pickle

# Load the dictionary from a .pkl file
with open("output.pkl", "rb") as f:
    my_dict = pickle.load(f)

# Now you can use it like a normal dictionary
print(my_dict)