The `2_balance_data.py` script loads in the training_data located in the '/training_data' folder and balances that data based to prevent the model from overtraining to an over-representated label. E.g. if all of the training_data says to run forward, then the model will only run forward.  

![Unbalanced data example](https://github.com/westpoint-neural-networks/final-project-treturner/blob/master/assets/ubalanced.gif)

### Imports
```py
import numpy as np
import pandas as pd

from collections import Counter
from random import shuffle
```

### Loading training_data (lines 5-8)
Object arrays, like numpy arrays, cannot be loaded if allow_pickle=False. This section of code is a workaround to this issue.
```py
np_load_old = np.load
np.load = lambda *a,**k: np_load_old(*a, allow_pickle=True, **k)
training_data = list(np.load(file_name))
np.load = np_load_old
```

### Label lists (lines 10-17)
These lists will hold the data that corresponds to each label. This is a way to separate the data into their specific labels.
```py
lefts = []
rights = []
forwards = []
fwdLeft = []
fwdRight = []
punches = []
fwdPunches = []
nothing = []
```

### Separating data into labels (lines 19-38)
For every [sample, label] pair in the training_data, this loop will append that pair to its respective label list defined above. 'Backward,' 'Back-left,' and 'Back-right' labels are not included in the balanced dataset as the model doesn't need to move backward.
```py
for data in train_data:
  img = data[0]       # screen data
  choice = data[1]    # keyboard data

  # append the [image, key press] data pair to its respective label list
  if choice == [0,0,1,0,0,0,0,0,0,0,0]:
    lefts.append([img,choice])
  elif choice == [1,0,0,0,0,0,0,0,0,0,0]:
    forwards.append([img,choice])
  elif choice == [0,0,0,1,0,0,0,0,0,0,0]:
    rights.append([img,choice])
  elif choice == [0,0,0,0,0,1,0,0,0,0,0]:
    fwdRight.append([img,choice])
  elif choice == [0,0,0,0,1,0,0,0,0,0,0]:
    fwdLeft.append([img,choice])
  elif choice == [0,0,0,0,0,0,0,0,1,0,0]:
    punches.append([img,choice])
  elif choice == [0,0,0,0,0,0,0,0,0,1,0]:
    fwdPunches.append([img,choice])
  elif choice == [0,0,0,0,0,0,0,0,0,0,1]:
    nothing.append([img,choice])
```

### Shuffling label lists (40-47)
Shuffles the labels are shuffled to ensure that the data is representative of the entire training_data set, rather than taking just the first part of the data in the next latter parts of the script.
```py
shuffle(forwards)
shuffle(lefts)
shuffle(rights)
shuffle(fwdLeft)
shuffle(fwdRight)
shuffle(punches)
shuffle(fwdPunches)
shuffle(nothing)
```

### Re-size label lists (lines 49-56)
Limits the max size of each label to the length of 'forward-left' or 'forward-right' whichever list is shorter. This proportionately balances out all the labels to boost the representation of punching data, without misrepresentation the movement data.
```py
# re-sizes forwards to the minimum of forward-left or forward-right
forwards = forwards[:len(fwdLeft)][:len(fwdRight)]

# re-sizes the max length of every other label list to forwards. 
lefts = lefts[:len(forwards)]
rights = rights[:len(forwards)]
fwdLeft = fwdLeft[:len(forwards)]
fwdRight = fwdRight[:len(forwards)]
punches = punches[:len(forwards)]
fwdPunches = fwdPunches[:len(forwards)]
nothing = nothing[:len(forwards)]
```

### Finalize and save the balanced training data
Compiles the separate label lists into a final dataset that is saved as 'training_data_balanced.npy' in the 'training_data' folder.
```py
final_data = forwards + lefts + rights + fwdRight + fwdLeft + punches + fwdPunches + nothing

# shuffles the data one last time and acknowledges that the script is complete
shuffle(final_data)
print("Data balanced.")

# saves the balanced training data to be used for training the model
np.save('training_data/training_data_balanced.npy', final_data)
```