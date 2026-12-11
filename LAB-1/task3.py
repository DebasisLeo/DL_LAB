import numpy as np
from tensorflow import keras
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

iris = load_iris()
X = iris.data
Y = iris.target
print(f"number of samples : {X.shape[0]}")
print(f"number of features : {X.shape[1]}")
print(f"number of classes : {len(np.unique(Y))}")
print(f"target names : {iris.target_names}")

X_train, X_test, Y_train, Y_test = train_test_split(
    X, Y, test_size=0.2, random_state=42, stratify=Y
)

scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.fit_transform(X_test)

model = keras.Sequential(
    [
        keras.layers.Input(shape=(4,)),
        keras.layers.Dense(16, activation="relu"),
        keras.layers.Dense(8, activation="relu"),
        keras.layers.Dense(3, activation="softmax"),
    ]
)


model.summary()

model.compile(
    optimizer="adam", loss="sparse_categorical_crossentropy", metrics=["accuracy"]
)

history = model.fit(X_train, Y_train,epochs=50, validation_split=0.2, batch_size=16, verbose=1)

loss,accuracy=model.evaluate(
    X_test,Y_test,verbose=0
)
print(f"loss : {loss}")
print(f"accuracy : {accuracy}")

sample=X_test[0].reshape(1,-1)
prediction=model.predict(
    sample,verbose=0
)

predicted_class=np.argmax(prediction)

print(f"probabilities : {prediction}")
print(f"prediction_class : {predicted_class}")
print(f"predicted flowers : {iris.target_names[predicted_class]}")
print(f"Actual Flower : {iris.target_names[Y_test[0]]}")

