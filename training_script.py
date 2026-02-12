import numpy as np
import matplotlib.pyplot as plt

from keras import layers, callbacks, models, utils


# Load the training dataset
train_ds = utils.image_dataset_from_directory(
    "C:\\Users\\bbnro\\Downloads\\archive (1)\\train",
    labels='inferred',
    label_mode='categorical',
    color_mode='grayscale',
    interpolation='bilinear',
    image_size=(48, 48)
     
)
# Load the validation dataset
for img, label in train_ds.take(1):
    print(img.shape)

#cell 4

plt.figure(figsize=(5,2))
for i in range(10):
    plt.subplot(2,5, i+1)
    plt.imshow(img[i].numpy().astype('uint8'), cmap='gray')
    print(train_ds.class_names[np.argmax(label[i])])
    plt.axis('off')
plt.show()

# img_normalizer = layers.Rescaling(1./255)

# train_ds = train_ds.map(
#     lambda x, y: (img_normalizer(x), y)
# 
train_ds

# Build the CNN model

inputs = layers.Input(shape=(48, 48, 1))
x = layers.Rescaling(1./255)(inputs)

x = layers.Conv2D(32, 3, activation='relu', padding="same")(x)
x = layers.BatchNormalization()(x)
x = layers.MaxPooling2D()(x)

x = layers.Conv2D(64, 3, activation='relu', padding="same")(x)
x = layers.BatchNormalization()(x)
x = layers.MaxPooling2D()(x)

x = layers.Conv2D(128, 3, activation='relu', padding="same")(x)
x = layers.BatchNormalization()(x)
x = layers.MaxPooling2D()(x)

x = layers.Flatten()(x)
x = layers.Dense(256, activation='relu')(x)
x = layers.Dense(128, activation='relu')(x)
outputs = layers.Dense(7, activation='softmax')(x)

cnn_model = models.Model(inputs, outputs)
cnn_model.summary()

#next, compile the model
cnn_model.compile(
    loss='categorical_crossentropy',
    optimizer='Adam',
    metrics=['accuracy']
)

#callbacks

model_checkpoint = callbacks.ModelCheckpoint(
    "trained_cnn.keras",
    monitor='val_loss',
    save_best_only=True
)

tensorboard = callbacks.TensorBoard(log_dir='./log')

earlyspot = callbacks.EarlyStopping(patience='1')

# Train the model
cnn_model.fit(train_ds, epochs=40, callbacks=[model_checkpoint, tensorboard, earlyspot])