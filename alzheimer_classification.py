import tensorflow as tf
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import gradio as gr

from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.applications import DenseNet169
from tensorflow.keras.applications import ResNet50

from tensorflow.keras.layers import Dense
from tensorflow.keras.layers import Dropout
from tensorflow.keras.layers import GlobalAveragePooling2D

from tensorflow.keras.models import Model
from tensorflow.keras.optimizers import Adam

from sklearn.metrics import accuracy_score
from sklearn.metrics import precision_score
from sklearn.metrics import recall_score
from sklearn.metrics import f1_score

DATASET_PATH = "dataset"

IMG_SIZE = (224,224)

BATCH_SIZE = 8

EPOCHS = 1

train_datagen = ImageDataGenerator(
    rescale=1./255,
    validation_split=0.3,
    rotation_range=20,
    horizontal_flip=True,
    zoom_range=0.2
)

train_generator = train_datagen.flow_from_directory(
    DATASET_PATH,
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_mode='categorical',
    subset='training'
)

val_generator = train_datagen.flow_from_directory(
    DATASET_PATH,
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_mode='categorical',
    subset='validation'
)

def build_densenet():

    base_model = DenseNet169(
        weights='imagenet',
        include_top=False,
        input_shape=(224,224,3)
    )

    base_model.trainable = False

    x = base_model.output

    x = GlobalAveragePooling2D()(x)

    x = Dense(256,activation='relu')(x)

    x = Dropout(0.5)(x)

    output = Dense(4,activation='softmax')(x)

    model = Model(
        inputs=base_model.input,
        outputs=output
    )

    model.compile(
        optimizer=Adam(0.0001),
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )

    return model


def build_resnet():

    base_model = ResNet50(
        weights='imagenet',
        include_top=False,
        input_shape=(224,224,3)
    )

    base_model.trainable = False

    x = base_model.output

    x = GlobalAveragePooling2D()(x)

    x = Dense(256,activation='relu')(x)

    x = Dropout(0.5)(x)

    output = Dense(4,activation='softmax')(x)

    model = Model(
        inputs=base_model.input,
        outputs=output
    )

    model.compile(
        optimizer=Adam(0.0001),
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )

    return model


print("Training DenseNet169...")

densenet = build_densenet()

densenet.fit(
    train_generator,
    validation_data=val_generator,
    epochs=EPOCHS
)

densenet.save("densenet169_alzheimer.h5")

print("Training ResNet50...")

resnet = build_resnet()

resnet.fit(
    train_generator,
    validation_data=val_generator,
    epochs=EPOCHS
)

resnet.save("resnet50_alzheimer.h5")

CLASSES = [
    "MildDemented",
    "ModerateDemented",
    "NonDemented",
    "VeryMildDemented"
]

def predict_mri(image, model_name):

    image = image.resize((224,224))

    image = np.array(image)/255.0

    image = np.expand_dims(image, axis=0)

    if model_name == "DenseNet169":
        pred = densenet.predict(image)
    else:
        pred = resnet.predict(image)

    idx = np.argmax(pred)

    confidence = np.max(pred) * 100

    return (
        CLASSES[idx],
        f"{confidence:.2f}%"
    )


app = gr.Interface(
    fn=predict_mri,
    inputs=[
        gr.Image(type="pil"),
        gr.Dropdown(
            ["DenseNet169","ResNet50"],
            value="DenseNet169"
        )
    ],
    outputs=[
        "text",
        "text"
    ],
    title="Alzheimer MRI Classification"
)

app.launch()