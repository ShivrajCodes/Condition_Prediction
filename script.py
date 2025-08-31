import os
import cv2
import numpy as np
from sklearn.model_selection import train_test_split
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.models import Model
from tensorflow.keras.layers import GlobalAveragePooling2D, Dense, Dropout
from tensorflow.keras.callbacks import EarlyStopping

IMAGE_HEIGHT = 224
IMAGE_WIDTH = 224
NUM_CLASSES = 5
DATASET_PATH = "DATASET"
classes = ["earthquake", "fire", "snow", "water", "normal"]
IMAGES_PER_CLASS = 50

images = []
labels = []

for idx, cls in enumerate(classes):
    cls_path = os.path.join(DATASET_PATH, cls)
    if not os.path.exists(cls_path):
        print(f"Warning: Folder '{cls}' does not exist!")
        continue
    img_files = os.listdir(cls_path)[:IMAGES_PER_CLASS]
    for img_name in img_files:
        img_path = os.path.join(cls_path, img_name)
        try:
            img = cv2.imread(img_path)
            if img is None:
                continue
            img = cv2.resize(img, (IMAGE_WIDTH, IMAGE_HEIGHT))
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            images.append(img / 255.0)
            labels.append(idx)
        except Exception as e:
            print(f"Error loading {img_path}: {e}")

images = np.array(images)
labels = to_categorical(labels, NUM_CLASSES)

X_train, X_val, y_train, y_val = train_test_split(
    images, labels, test_size=0.2, random_state=42, shuffle=True
)

train_datagen = ImageDataGenerator(
    rotation_range=20,
    zoom_range=0.15,
    width_shift_range=0.2,
    height_shift_range=0.2,
    horizontal_flip=True,
    fill_mode="nearest"
)

val_datagen = ImageDataGenerator()

train_generator = train_datagen.flow(X_train, y_train, batch_size=8)
val_generator = val_datagen.flow(X_val, y_val, batch_size=8)

base_model = MobileNetV2(weights='imagenet', include_top=False, input_shape=(IMAGE_HEIGHT, IMAGE_WIDTH, 3))
x = base_model.output
x = GlobalAveragePooling2D()(x)
x = Dense(256, activation='relu')(x)
x = Dropout(0.5)(x)
predictions = Dense(NUM_CLASSES, activation='softmax')(x)
model = Model(inputs=base_model.input, outputs=predictions)

for layer in base_model.layers:
    layer.trainable = False

model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])
model.summary()

early_stop = EarlyStopping(monitor='val_loss', patience=5, restore_best_weights=True)

history = model.fit(
    train_generator,
    validation_data=val_generator,
    epochs=20,
    callbacks=[early_stop]
)

cap = cv2.VideoCapture(0)
frame_count = 0
label_text = "Loading..."

while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame_count += 1
    if frame_count % 3 == 0:
        try:
            img = cv2.resize(frame, (IMAGE_WIDTH, IMAGE_HEIGHT))
            img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            img_input = np.expand_dims(img_rgb / 255.0, axis=0)
            pred = model.predict(img_input, verbose=0)
            class_idx = np.argmax(pred)
            label_text = classes[class_idx]
        except Exception as e:
            label_text = "Error"

    cv2.putText(frame, f"Condition: {label_text}", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0,0,255), 2)
    cv2.imshow("Real-Time Condition Detection", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
