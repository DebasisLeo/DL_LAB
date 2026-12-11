import tensorflow as tf


A=tf.constant(
    [
        [1,2],
        [3,4]
    ]
)

B=tf.constant([
    [5,6],
    [7,8]
])


print(A.shape)
print(B.shape)
print(A.ndim)
print(B.ndim)

add=A+B
print(add)

mul=A*B
print(mul)

mat_mul=tf.matmul(A,B)
print(mat_mul)


l_rate=0.1
x=tf.Variable(3.0)

with tf.GradientTape() as tape:
    y=x**2+2*x+1

gradient=tape.gradient(y,x)

x_new = x - l_rate * gradient

print(f"value of x : {x.numpy()}")
print(f"value of y : {y.numpy()}")
print(f"gradient : {gradient.numpy()}")
print(f"new value of x : {x_new.numpy()}")



