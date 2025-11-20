import os
import random

import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
from tensorflow.keras.layers import (Conv2D, MaxPooling2D, AveragePooling2D,
                                   Flatten, Dense, Dropout, BatchNormalization,
                                   Input, Activation, concatenate, GlobalAveragePooling2D)
from tensorflow.keras.models import Model
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.preprocessing import image
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.applications.inception_v3 import preprocess_input

from sklearn.metrics import confusion_matrix, classification_report, precision_score, recall_score, f1_score

# Налаштування tensorflow
policy = tf.keras.mixed_precision.Policy('mixed_float16')
tf.keras.mixed_precision.set_global_policy(policy)

tf.config.optimizer.set_jit(False)

physical_devices = tf.config.list_physical_devices('GPU')
if physical_devices:
    tf.config.experimental.set_memory_growth(physical_devices[0], True)

# Шлях до даних
extract_path = "/home/pavlo/datasets/animals_inception"
img_size = (299, 299)  # Inception-v3 використовує 299x299
batch_size = 32

# Методи розмноження даних
datagen = ImageDataGenerator(
    preprocessing_function=preprocess_input,
    validation_split=0.2,
    rotation_range=20,
    width_shift_range=0.2,
    height_shift_range=0.2,
    horizontal_flip=True
)

train_generator = datagen.flow_from_directory(
    extract_path,
    target_size=img_size,
    batch_size=batch_size,
    class_mode='categorical',
    subset='training',
    shuffle=True
)

val_generator = datagen.flow_from_directory(
    extract_path,
    target_size=img_size,
    batch_size=batch_size,
    class_mode='categorical',
    subset='validation',
    shuffle=False
)


def multiple_outputs_generator(generator):
    while True:
        X, y = next(generator)

        yield X, {'main_output': y, 'aux_output': y}

# Створюємо обгорнуті генератори для навчання
train_generator_multi = multiple_outputs_generator(train_generator)
val_generator_multi = multiple_outputs_generator(val_generator)

num_classes = len(train_generator.class_indices)


# Функції для створення блоків Inception-v3
def conv_bn_activation(x, filters, kernel_size, strides=(1, 1), padding='same', activation='relu', use_bias=False):
    """Helper function: Conv2D -> BatchNormalization -> Activation"""
    x = Conv2D(filters, kernel_size, strides=strides, padding=padding, use_bias=use_bias)(x)
    x = BatchNormalization()(x)
    x = Activation(activation)(x)
    return x


def inception_v3_stem(inputs):
    """Stem блок"""
    # Перша частина
    x = conv_bn_activation(inputs, 32, (3, 3), strides=(2, 2), padding='valid')  # 149x149
    x = conv_bn_activation(x, 32, (3, 3), padding='valid')  # 147x147
    x = conv_bn_activation(x, 64, (3, 3), padding='same')  # 147x147

    # Гілка 1
    branch1 = MaxPooling2D((3, 3), strides=(2, 2), padding='valid')(x)

    # Гілка 2
    branch2 = conv_bn_activation(x, 96, (3, 3), strides=(2, 2), padding='valid')

    # Об'єднаня гілок
    x = concatenate([branch1, branch2], axis=-1)  # 73x73

    # Друга частина stem
    branch1 = conv_bn_activation(x, 64, (1, 1))
    branch1 = conv_bn_activation(branch1, 96, (3, 3), padding='valid')

    branch2 = conv_bn_activation(x, 64, (1, 1))
    branch2 = conv_bn_activation(branch2, 64, (7, 1))
    branch2 = conv_bn_activation(branch2, 64, (1, 7))
    branch2 = conv_bn_activation(branch2, 96, (3, 3), padding='valid')

    x = concatenate([branch1, branch2], axis=-1)  # 71x71

    # Фінальна частина stem
    branch1 = conv_bn_activation(x, 192, (3, 3), strides=(2, 2), padding='valid')
    branch2 = MaxPooling2D((3, 3), strides=(2, 2), padding='valid')(x)

    return concatenate([branch1, branch2], axis=-1)  # 35x35


def inception_v3_block_A(x, filters_1x1, filters_3x3, filters_5x5, filters_pool):
    """Inception Block Type A"""
    # Гілка 1: 1x1
    branch1 = conv_bn_activation(x, filters_1x1, (1, 1))

    # Гілка 2: 1x1 -> 3x3
    branch2 = conv_bn_activation(x, filters_3x3[0], (1, 1))
    branch2 = conv_bn_activation(branch2, filters_3x3[1], (3, 3))

    # Гілка 3: 1x1 -> 3x3 -> 3x3 (факторизація 5x5)
    branch3 = conv_bn_activation(x, filters_5x5[0], (1, 1))
    branch3 = conv_bn_activation(branch3, filters_5x5[1], (3, 3))
    branch3 = conv_bn_activation(branch3, filters_5x5[2], (3, 3))

    # Гілка 4: pooling -> 1x1
    branch4 = AveragePooling2D((3, 3), strides=(1, 1), padding='same')(x)
    branch4 = conv_bn_activation(branch4, filters_pool, (1, 1))

    return concatenate([branch1, branch2, branch3, branch4])


def inception_v3_block_B(x, filters_1x1, filters_7x7, filters_7x7_double, filters_pool):
    """Inception Block Type B"""
    # Гілка 1: 1x1
    branch1 = conv_bn_activation(x, filters_1x1, (1, 1))

    # Гілка 2: 1x1 -> 1x7 -> 7x1
    branch2 = conv_bn_activation(x, filters_7x7[0], (1, 1))
    branch2 = conv_bn_activation(branch2, filters_7x7[1], (1, 7))
    branch2 = conv_bn_activation(branch2, filters_7x7[2], (7, 1))

    # Гілка 3: 1x1 -> 1x7 -> 7x1 -> 1x7 -> 7x1
    branch3 = conv_bn_activation(x, filters_7x7_double[0], (1, 1))
    branch3 = conv_bn_activation(branch3, filters_7x7_double[1], (1, 7))
    branch3 = conv_bn_activation(branch3, filters_7x7_double[2], (7, 1))
    branch3 = conv_bn_activation(branch3, filters_7x7_double[3], (1, 7))
    branch3 = conv_bn_activation(branch3, filters_7x7_double[4], (7, 1))

    # Гілка 4: pooling -> 1x1
    branch4 = AveragePooling2D((3, 3), strides=(1, 1), padding='same')(x)
    branch4 = conv_bn_activation(branch4, filters_pool, (1, 1))

    return concatenate([branch1, branch2, branch3, branch4])


def inception_v3_block_C(x, filters_1x1, filters_3x3, filters_3x3_double, filters_pool):
    """Inception Block Type C"""
    # Гілка 1: 1x1
    branch1 = conv_bn_activation(x, filters_1x1, (1, 1))

    # Гілка 2: 1x1 -> 1x3 + 3x1
    branch2 = conv_bn_activation(x, filters_3x3[0], (1, 1))
    branch2_1 = conv_bn_activation(branch2, filters_3x3[1], (1, 3))
    branch2_2 = conv_bn_activation(branch2, filters_3x3[1], (3, 1))
    branch2 = concatenate([branch2_1, branch2_2], axis=-1)

    # Гілка 3: 1x1 -> 3x3 -> 1x3 + 3x1
    branch3 = conv_bn_activation(x, filters_3x3_double[0], (1, 1))
    branch3 = conv_bn_activation(branch3, filters_3x3_double[1], (3, 3))
    branch3_1 = conv_bn_activation(branch3, filters_3x3_double[2], (1, 3))
    branch3_2 = conv_bn_activation(branch3, filters_3x3_double[2], (3, 1))
    branch3 = concatenate([branch3_1, branch3_2], axis=-1)

    # Гілка 4: pooling -> 1x1
    branch4 = AveragePooling2D((3, 3), strides=(1, 1), padding='same')(x)
    branch4 = conv_bn_activation(branch4, filters_pool, (1, 1))

    return concatenate([branch1, branch2, branch3, branch4])


def reduction_block_A(x, filters_3x3, filters_5x5):
    """Reduction Block Type A"""
    # Гілка 1: 3x3 с stride=2
    branch1 = conv_bn_activation(x, filters_3x3, (3, 3), strides=(2, 2), padding='valid')

    # Гілка 2: 1x1 -> 3x3 -> 3x3 с stride=2
    branch2 = conv_bn_activation(x, 64, (1, 1))
    branch2 = conv_bn_activation(branch2, 64, (3, 3))
    branch2 = conv_bn_activation(branch2, filters_5x5, (3, 3), strides=(2, 2), padding='valid')

    # Гілка 3: pooling
    branch3 = MaxPooling2D((3, 3), strides=(2, 2), padding='valid')(x)

    return concatenate([branch1, branch2, branch3], axis=-1)


def reduction_block_B(x, filters_3x3):
    """Reduction Block Type B"""
    # Гілка 1: 1x1 -> 3x3 с stride=2
    branch1 = conv_bn_activation(x, 192, (1, 1))
    branch1 = conv_bn_activation(branch1, filters_3x3, (3, 3), strides=(2, 2), padding='valid')

    # Гілка 2: 1x1 -> 1x7 -> 7x1 -> 3x3 с stride=2
    branch2 = conv_bn_activation(x, 192, (1, 1))
    branch2 = conv_bn_activation(branch2, 192, (1, 7))
    branch2 = conv_bn_activation(branch2, 192, (7, 1))
    branch2 = conv_bn_activation(branch2, filters_3x3, (3, 3), strides=(2, 2), padding='valid')

    # Гілка 3: pooling
    branch3 = MaxPooling2D((3, 3), strides=(2, 2), padding='valid')(x)

    return concatenate([branch1, branch2, branch3], axis=-1)


def create_auxiliary_classifier(x, num_classes, name=None):
    """Auxiliary classifier for Inception v3"""
    aux = AveragePooling2D((5, 5), strides=(3, 3))(x)
    aux = conv_bn_activation(aux, 128, (1, 1))
    aux = Flatten()(aux)
    aux = Dense(1024, activation='relu')(aux)
    aux = Dropout(0.7)(aux)
    aux = Dense(num_classes, activation='softmax', name=name)(aux)
    return aux


def create_model(input_shape, num_classes):
    inputs = Input(shape=input_shape)

    # Stem
    x = inception_v3_stem(inputs)  # 35x35

    # 3x Inception-A blocks
    for _ in range(3):
        x = inception_v3_block_A(x, 64, [48, 64], [64, 96, 96], 32)

    # Reduction-A
    x = reduction_block_A(x, 384, 64)  # 17x17

    # 5x Inception-B blocks
    for _ in range(5):
        x = inception_v3_block_B(x, 384, [192, 224, 256], [192, 192, 224, 224, 256], 128)

    # Auxiliary classifier
    aux_output = create_auxiliary_classifier(x, num_classes, name='aux_output')

    # Reduction-B
    x = reduction_block_B(x, 256)  # 8x8

    # 2x Inception-C blocks
    for _ in range(2):
        x = inception_v3_block_C(x, 256, [384, 256], [384, 448, 512, 256], 256)

    # Final part
    x = GlobalAveragePooling2D()(x)
    x = Dropout(0.2)(x)
    main_output = Dense(num_classes, activation='softmax', name='main_output', dtype='float32')(x)

    # Модель тепер повертає список [main, aux]
    model = Model(inputs, [main_output, aux_output])
    return model


if os.path.exists("my_model.keras"):
    model = tf.keras.models.load_model("my_model.keras")
else:
    model = create_model((*img_size, 3), num_classes)

    # Компіляція моделі
    optimizer = Adam(learning_rate=0.0001)
    optimizer = tf.keras.mixed_precision.LossScaleOptimizer(optimizer)
    model.compile(
        optimizer=optimizer,
        loss={
            'main_output': 'categorical_crossentropy',
            'aux_output': 'categorical_crossentropy'
        },
        loss_weights={
            'main_output': 1.0,
            'aux_output': 0.3
        },
        metrics={
            'main_output': 'accuracy',
            'aux_output': 'accuracy'
        }
    )

    model.summary()

    steps_per_epoch = train_generator.samples // batch_size
    validation_steps = val_generator.samples // batch_size

    # Навчання моделі
    history = model.fit(
        train_generator_multi,
        epochs=30,
        steps_per_epoch=steps_per_epoch,
        validation_data=val_generator_multi,
        validation_steps=validation_steps
    )

    # Оцінка моделі
    print("\nЗагальні метрики:")
    # model.evaluate поверне список: [total_loss, main_loss, aux_loss, main_acc, aux_acc]
    eval_results = model.evaluate(val_generator_multi, steps=validation_steps)
    print(f"Total Loss: {eval_results[0]:.4f}")
    print(f"Main Accuracy: {eval_results[3]:.4f}")

    y_true = val_generator.classes

    # model.predict поверне список з двох масивів. Беремо перший [0]
    predictions_all = model.predict(val_generator)
    y_pred_proba = predictions_all[0]

    y_pred = np.argmax(y_pred_proba, axis=1)

    precision = precision_score(y_true, y_pred, average='weighted')
    recall = recall_score(y_true, y_pred, average='weighted')
    f1 = f1_score(y_true, y_pred, average='weighted')
    print(f"Precision: {precision:.4f}")
    print(f"Recall: {recall:.4f}")
    print(f"F1-Score: {f1:.4f}")

    # Матриця помилок
    print("\nМатриця помилок:")
    cm = confusion_matrix(y_true, y_pred)
    print(cm)

    # Детальна оцінка
    print("\nДетальна оцінка за класами:")
    class_report = classification_report(y_true, y_pred, target_names=list(train_generator.class_indices.keys()))
    print(class_report)

    # Графіки
    acc = history.history['main_output_accuracy']
    val_acc = history.history['val_main_output_accuracy']
    loss = history.history['loss']
    val_loss = history.history['val_loss']
    epochs_range = range(len(acc))

    plt.figure(figsize=(12, 5))
    plt.subplot(1, 2, 1)
    plt.plot(epochs_range, acc, label='Точність на тренуванні')
    plt.plot(epochs_range, val_acc, label='Точність на валідації')
    plt.legend()
    plt.title('Графік точності')

    plt.subplot(1, 2, 2)
    plt.plot(epochs_range, loss, label='Втрати на тренуванні')
    plt.plot(epochs_range, val_loss, label='Втрати на валідації')
    plt.legend()
    plt.title('Графік втрат')
    plt.savefig(f"output/training.png")
    plt.show()

    # Збереження моделі
    model.save("my_model.keras")


# Функція для розпізнавання нових зображень
def predict_image(model, img_path, class_names, target_size=img_size):
    img = image.load_img(img_path, target_size=target_size)
    img_array = image.img_to_array(img)
    img_array = np.expand_dims(img_array, axis=0)
    img_array = preprocess_input(img_array)

    # Отримуємо передбачення (список)
    predictions = model.predict(img_array)

    # Беремо тільки головний вихід (index 0)
    main_predictions = predictions[0]

    predicted_class = class_names[np.argmax(main_predictions)]
    confidence = np.max(main_predictions)

    return predicted_class, confidence


# Тестування на випадковому зображенні з набору даних
class_names = list(train_generator.class_indices.keys())
random_class = random.choice(class_names)
random_image_path = random.choice(os.listdir(f"{extract_path}/{random_class}"))
img_path = f"{extract_path}/{random_class}/{random_image_path}"

predicted_class, confidence = predict_image(model, img_path, class_names)

img = image.load_img(img_path, target_size=img_size)
plt.imshow(img)
plt.axis('off')
plt.title(f"Очікуваний: {random_class}\nПередбачений: {predicted_class}\nВпевненість: {con  fidence:.2f}")
plt.savefig(f"output/random_image_test.png")
plt.show()

# Тестування на нових зображеннях (не з набору даних)
test_images_dir = "/mnt/c/Studies/7_semester/!Лабы/Нейронки/labs/lab5/custom_img"
if os.path.exists(test_images_dir):
    test_images = [os.path.join(test_images_dir, f) for f in os.listdir(test_images_dir)
                   if f.lower().endswith(('.png', '.jpg', '.jpeg'))]
    random.shuffle(test_images)

    for test_img_path in test_images:
        predicted_class, confidence = predict_image(model, test_img_path, class_names)

        img = image.load_img(test_img_path, target_size=img_size)
        plt.imshow(img)
        plt.axis('off')
        plt.title(f"Передбачений клас: {predicted_class}\nВпевненість: {confidence:.2f}")
        plt.savefig(f"output/{test_img_path.split('/')[-1]}_image_test.png")
        plt.show()
