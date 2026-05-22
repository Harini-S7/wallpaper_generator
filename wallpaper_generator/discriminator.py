from tensorflow.keras.layers import Conv2D
from tensorflow.keras.layers import Flatten
from tensorflow.keras.layers import Dense
from tensorflow.keras.layers import Dropout
from tensorflow.keras.layers import LeakyReLU
from tensorflow.keras.models import Sequential

IMG_SHAPE = (64, 64, 3)

def build_discriminator(condition_dim):

    model = Sequential()

    model.add(Conv2D(
        64,
        kernel_size=4,
        strides=2,
        padding='same',
        input_shape=IMG_SHAPE
    ))

    model.add(LeakyReLU(alpha=0.2))

    model.add(Dropout(0.3))

    model.add(Flatten())

    model.add(Dense(
        1,
        activation='sigmoid'
    ))

    return model