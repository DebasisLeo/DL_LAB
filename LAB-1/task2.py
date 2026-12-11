import numpy as np
import tensorflow as tf
from tensorflow import keras
import matplotlib.pyplot as plt

X = np.array(
    [[0, 0], [0, 1], [1, 0], [1, 1], [0.2, 0.1], [0.9, 0.8], [0.1, 0.9], [0.8, 0.2]],
    dtype=np.float32,
)

Y = np.array([0, 0, 0, 1, 0, 1, 0, 1], dtype=np.float32)

model = keras.Sequential(
    [
        keras.layers.Input(shape=(2,)),
        keras.layers.Dense(8, activation="relu"),
        keras.layers.Dense(4, activation="relu"),
        keras.layers.Dense(1, activation="sigmoid"),
    ]
)

model.compile(optimizer="adam", loss="binary_crossentropy", metrics=["accuracy"])


model.summary()


history = model.fit(X, Y, epochs=50, validation_split=0.25, verbose=1)

loss, accuracy = model.evaluate(X, Y, verbose=0)

print(f"loss : {loss} and accuracy : {accuracy}")


sample = np.array([[1, 1]], dtype=np.float32)
probability=model.predict(sample,verbose=0)[0][0]
predicted_class=1 if probability >=0.5 else 0

print(f"probability : {probability}")

print(f"predicted_class : {predicted_class}")
total_parameters=sum(
    np.prod(variable.shape)
    for variable in model.trainable_variables
    
)


print(f"total_parameter : {total_parameters}")

plt.plot(history.history["loss"],label="training loss")
plt.plot(history.history["val_loss"],label="validation loss")

plt.xlabel("epoch")
plt.ylabel("loss")
plt.legend()

plt.show()

