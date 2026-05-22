import numpy as np
import tensorflow as tf

from tensorflow.keras.optimizers import Adam

from generator import build_generator
from discriminator import build_discriminator

latent_dim = 100
condition_dim = 3

generator = build_generator(
    latent_dim,
    condition_dim
)

discriminator = build_discriminator(
    condition_dim
)

discriminator.compile(
    loss='binary_crossentropy',
    optimizer=Adam(0.0002, 0.5),
    metrics=['accuracy']
)

noise_input = tf.keras.Input(
    shape=(latent_dim + condition_dim,)
)

generated_image = generator(noise_input)

discriminator.trainable = False

validity = discriminator(generated_image)

combined = tf.keras.Model(
    noise_input,
    validity
)

combined.compile(
    loss='binary_crossentropy',
    optimizer=Adam(0.0002, 0.5)
)

epochs = 10
batch_size = 32

for epoch in range(epochs):

    noise = np.random.normal(
        0,
        1,
        (batch_size, latent_dim)
    )

    condition = np.random.randint(
        0,
        2,
        (batch_size, condition_dim)
    )

    gen_input = np.concatenate(
        [noise, condition],
        axis=1
    )

    fake_images = generator.predict(
        gen_input
    )

    real_images = np.random.normal(
        0,
        1,
        (batch_size, 64, 64, 3)
    )

    d_loss_real = discriminator.train_on_batch(
        real_images,
        np.ones((batch_size, 1))
    )

    d_loss_fake = discriminator.train_on_batch(
        fake_images,
        np.zeros((batch_size, 1))
    )

    g_loss = combined.train_on_batch(
        gen_input,
        np.ones((batch_size, 1))
    )

    print(
        f"Epoch {epoch} | G Loss: {g_loss}"
    )

generator.save("models/generator.h5")