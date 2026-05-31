import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense

# =========================
# DATASET PATHS
# =========================

train_path = r'C:\Users\aashr\OneDrive\Desktop\Pneumonia_Detection_CNN\dataset\chest_xray\train'

test_path = r'C:\Users\aashr\OneDrive\Desktop\Pneumonia_Detection_CNN\dataset\chest_xray\test'

val_path = r'C:\Users\aashr\OneDrive\Desktop\Pneumonia_Detection_CNN\dataset\chest_xray\val'

# =========================
# IMAGE PREPROCESSING
# =========================

train_datagen = ImageDataGenerator(rescale=1./255)

test_datagen = ImageDataGenerator(rescale=1./255)

val_datagen = ImageDataGenerator(rescale=1./255)

# =========================
# LOAD TRAIN DATA
# =========================

train_data = train_datagen.flow_from_directory(
    train_path,
    target_size=(150, 150),
    batch_size=32,
    class_mode='binary'
)

# =========================
# LOAD TEST DATA
# =========================

test_data = test_datagen.flow_from_directory(
    test_path,
    target_size=(150, 150),
    batch_size=32,
    class_mode='binary'
)

# =========================
# LOAD VALIDATION DATA
# =========================

val_data = val_datagen.flow_from_directory(
    val_path,
    target_size=(150, 150),
    batch_size=32,
    class_mode='binary'
)

# =========================
# BUILD CNN MODEL
# =========================

model = Sequential()

model.add(Conv2D(32, (3,3), activation='relu', input_shape=(150,150,3)))
model.add(MaxPooling2D(2,2))

model.add(Conv2D(64, (3,3), activation='relu'))
model.add(MaxPooling2D(2,2))

model.add(Conv2D(128, (3,3), activation='relu'))
model.add(MaxPooling2D(2,2))

model.add(Flatten())

model.add(Dense(128, activation='relu'))

model.add(Dense(1, activation='sigmoid'))

# =========================
# COMPILE MODEL
# =========================

model.compile(
    optimizer='adam',
    loss='binary_crossentropy',
    metrics=['accuracy']
)

# =========================
# TRAIN MODEL
# =========================

history = model.fit(
    train_data,
    validation_data=val_data,
    epochs=5
)

# =========================
# EVALUATE MODEL
# =========================

loss, accuracy = model.evaluate(test_data)

print(f"\nTest Accuracy: {accuracy * 100:.2f}%")

# =========================
# SAVE MODEL
# =========================

model.save("pneumonia_detection_model.h5")
import pickle

with open('history.pkl', 'wb') as f:
    pickle.dump(history.history, f)
    
print("\nModel saved successfully!")