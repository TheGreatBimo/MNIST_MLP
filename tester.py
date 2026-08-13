import data_loader
import network
import network_matrix

import time
import pickle

tr_d, va_d, ts_d = data_loader.load_data_wrapper()

layers = [784,30,10]
epochs = 30
mini_batch_size = 10
eta = 3.0


# No matrix
start = time.time()

mlp = network.Network(layers)
mlp.SGD(tr_d,epochs,mini_batch_size,eta)

end = time.time()

t1 = end-start

# Matrix version
start = time.time()

mlp_M = network_matrix.Network(layers)
mlp_M.SGD(tr_d,30,10,3.0)

end = time.time()

t2 = end-start

print("Time performance:")
print(f"Iterative implementation: {t1:.2f} seconds")
print(f"Matrix implementation: {t2:.2f} seconds")

print("Speed factor:",t1/t2)
print()

print("Accuracy")
print(f"Iterative implementation: {mlp.evaluate(ts_d)/10000} percent")
print(f"Matrix implementation: {mlp_M.evaluate(ts_d)/10000} percent")

input()