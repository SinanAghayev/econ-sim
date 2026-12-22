WAIT_FOR_INPUT = False  # If True, the program will wait for the user to press a key before continuing
VISUALIZE_GRAPHS = True  # If True, the program will display the graphs
KEYBOARD_CONTROLS = True  # If True, V/B/A/S keys control the run (needs the `keyboard` package)

AI_PERSON_EXISTS = True  # If True, the program will create an AI person. If False, the program will not create an AI person.
AI_TRAINING = True  # If False, the AI keeps its current policy and only acts (evaluation mode)
READ_FROM_FILE = False  # If True, the program will read from the data files. If False, the program will generate new data.
READ_NETWORKS_FROM_FILE = True  # If True, the program will read the neural network data from the files. If False, the program will generate new neural networks.

RECORD_METRICS = True  # If True, daily economy metrics are written to runs/<run>/metrics.csv
SEED = None  # Set to an int for reproducible runs
