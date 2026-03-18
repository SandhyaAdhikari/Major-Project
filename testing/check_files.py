import pickle

file_path = "testing/output.pkl"  # adjust path if needed
with open(file_path, "rb") as f:
    data = pickle.load(f)

# Check type
print(type(data))

# If it's a dictionary, check keys
if isinstance(data, dict):
    print(data.keys())

# Peek at some values
for key in data.keys():
    print(key, type(data[key]))
