The `3_train_model.py` script defines, trains, and saves a Keras model trained to the balanced training data. A diagram of the model's architecture is shown below. 

![Model diagram](https://github.com/westpoint-neural-networks/final-project-treturner/blob/master/assets/model_diagram.jpg)

### Imports
The CNN model outlined in the script is built upon Tensorflow using the Keras backend. 
```py
import keras
import numpy as np
import os
import tensorflow as tf

from keras.models import Sequential
from keras.layers import Dense, Dropout, Activation, Flatten
from keras.layers import Conv2D, MaxPooling2D, Conv3D
from sklearn.model_selection import train_test_split
```

### Constants and parameters (lines 10-18)
Defines the parameters for the image data and parameters that the model will use to fit the model to the data. 
```py
WIDTH = 80
HEIGHT = 60
NUM_OF_CLASSES = 11
LR = 0.0001
EPOCHS = 25
BATCH_SIZE = 32

# defines the directory that the model will be saved in
save_dir = os.path.join(os.getcwd(), 'saved_models')
model_name = 'new_model.h5'
```

### Loading training_data (lines 20-23)
Object arrays, like numpy arrays, cannot be loaded if allow_pickle=False. This section of code is a workaround to this issue.
```py
np_load_old = np.load
np.load = lambda *a,**k: np_load_old(*a, allow_pickle=True, **k)
training_data = list(np.load(file_name))
np.load = np_load_old
```

### Sectioning training and testing data (lines 25-28)
Uses scikit-learn's train_test_split method to split the dataset.
```py
# reshapes the image data to a tensor of the correct input shape of our model
X = np.array([i[0] for i in train_data]).reshape(-1,WIDTH,HEIGHT,1)
y = np.array([i[1] for i in train_data])

# uses scikit-learn to split the samples and labels into training and testing datasets
x_train, x_test, y_train, y_test = train_test_split(X, y, test_size=0.25)
```

### Data normalization (lines 30-33)
Normalizes the RGB data of each image based on the 0-255 scale of images to 0-1.
``` py
x_train = x_train.astype('float32')
x_test = x_test.astype('float32')
x_train /= 255
x_test /= 255
```

### Model architecture (lines 35-46)
This section of the script defines the structure of our Keras model.
```py
# establishes a sequential model structure
model = Sequential()

# model consists of two batches of layers that consist of two stacked convolutional layers,
# a maxpooling layer, and then dropout to prevent overfitting
model.add(Conv2D(32, (3, 3), padding='same', input_shape=x_train.shape[1:], activation='relu'))
model.add(Conv2D(32, (3, 3), activation='relu'))
model.add(MaxPooling2D(pool_size=(2, 2)))
model.add(Dropout(0.25))

model.add(Conv2D(64, (3, 3), padding='same', activation='relu'))
model.add(Conv2D(64, (3, 3), activation='relu'))
model.add(MaxPooling2D(pool_size=(2, 2)))
model.add(Dropout(0.25))

# the layers are then flattened and pushed through a softmax activated dense layer 
# that outputs a probability matrix of 11  classifications. 
model.add(Flatten())
model.add(Dense(128, activation='relu'))
model.add(Dense(NUM_OF_CLASSES, activation='softmax'))
```

### Compile model (lines 48-51)
Compiles the model with a loss of categorical cross-entropy and an RMS prop optimizer with a defined learning rate.
```py
opt = keras.optimizers.RMSprop(learning_rate=LR, decay=1e-6)
model.compile(loss='categorical_crossentropy',
              optimizer=opt,
              metrics=['accuracy'])
```

### Fitting the model (lines 53-57)
Fits the model to the split training data using the parameters defined at the top of the script. 
```py
model.fit(x_train, y_train,
          batch_size=BATCH_SIZE,
          epochs=EPOCHS,
          validation_data=(x_test, y_test),
          shuffle=True)
```

### Saving the model (lines 59-63)
Saves the model to the directory defined in the parameters section
```py
# creates the '/saved_models' directory if not present
if not os.path.isdir(save_dir):
  os.makedirs(save_dir)
model_path = os.path.join(save_dir, model_name)

# saves the model's weights as an .h5 model
model.save(model_path)
print('Saved trained model at %s ' % model_path)
```

### Scores (lines 65-67)
Returns the scores of the model based on the accuracy metric defined during model compilation. 
```py
scores = model.evaluate(x_test, y_test, verbose=1)
print('Test loss:', scores[0])
print('Test accuracy:', scores[1])
```