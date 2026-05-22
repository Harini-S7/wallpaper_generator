
import tensorflow as tf
from tensorflow.keras.layers import Dense, Reshape
from tensorflow.keras.layers import BatchNormalization
from tensorflow.keras.layers import LeakyReLU
from tensorflow.keras.layers import Conv2DTranspose
from tensorflow.keras.models import Sequential

def build_generator(latent_dim, condition_dim):

    model = Sequential()

    model.add(Dense(
        8 * 8 * 256,
        input_dim=latent_dim + condition_dim
    ))

    model.add(LeakyReLU(alpha=0.2))
    model.add(BatchNormalization())

    model.add(Reshape((8, 8, 256)))

    model.add(Conv2DTranspose(
        128,
        kernel_size=4,
        strides=2,
        padding='same'
    ))

    model.add(LeakyReLU(alpha=0.2))
    model.add(BatchNormalization())

    model.add(Conv2DTranspose(
        64,
        kernel_size=4,
        strides=2,
        padding='same'
    ))

    model.add(LeakyReLU(alpha=0.2))
    model.add(BatchNormalization())

    model.add(Conv2DTranspose(
        3,
        kernel_size=4,
        strides=2,
        padding='same',
        activation='tanh'
    ))

    return model