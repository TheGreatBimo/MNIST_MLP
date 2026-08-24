import numpy as np
import random

def sigmoid(z: np.ndarray) -> np.ndarray:
    return 1.0/(1.0+np.exp(-z))

def sigmoid_prime(z: np.ndarray) -> np.ndarray:
    return (1-sigmoid(z))*sigmoid(z)

class CrossEntropyCost():
    @staticmethod
    def f(a,y):
        return np.sum(np.nan_to_num(-y*np.log(a)-(1-y)*np.log(1-a)))
    
    @staticmethod
    def delta(z,a,y):
        return (a-y)

class QuadraticCost():
    @staticmethod
    def f(a,y):
        return 0.5*np.linalg.norm(a-y)**2
    
    @staticmethod
    def delta(z,a,y):
        return (a-y)*sigmoid_prime(z)

class Network():
    def __init__(self, sizes, cost = CrossEntropyCost):
        self.num_layers = len(sizes) # number of layers
        self.sizes = sizes # number of neurons in each layer
        self.default_weight_initializer()
        self.cost = cost # cost function
    
    def default_weight_initializer(self):
        """Initialize the weights using a Gaussian distribution with mean 0 and std 1/√n.
        Initialize the biases using a Gaussian distribution with mean 0 and std 1."""
        self.biases = [np.random.randn(y,1) for y in self.sizes[1:]]
        self.weights = [np.random.randn(y,x)/np.sqrt(x) for x,y in zip(self.sizes[:-1],self.sizes[1:])]

    def big_weight_initializer(self):
        """Initialize the weights and biases using a Gaussian distribution with mean 0 and std 1."""
        self.biases = [np.random.randn(y,1) for y in self.sizes[1:]]
        self.weights = [np.random.randn(y,x) for x,y in zip(self.sizes[:-1],self.sizes[1:])]

    def feedforward(self,a):
        """Return the output layer of the network, if "a" is input."""
        for b,w in zip(self.biases,self.weights): # biases and weights of each layer
            a = sigmoid(np.dot(w,a)+b) # matrix multiplication
        return a # output layer

    def SGD(self, training_data, epochs, mini_batch_size, eta, lmbda, validation_data=None):
        """Train the neural network using mini-batch stochastic
        gradient descent. This function uses matrix based approach over the loop based one."""
        if validation_data: n_validation = len(validation_data) # number of examples in the validation data
        n = len(training_data) # number of examples
        
        for j in range(epochs):
            random.shuffle(training_data)
            mini_batches = [training_data[k:k+mini_batch_size] for k in range(0,n,mini_batch_size)] # dividing training data into batches for SGD
            for mini_batch in mini_batches:
                X,Y = map(list,zip(*mini_batch))
                matrix_X = np.hstack(X) # putting all examples in the mini batch into a single matrix
                matrix_Y = np.hstack(Y)
                self.update_mini_batch(matrix_X, matrix_Y, eta, eta*lmbda/n)
            if validation_data:
                print(f"Epoch {j}: {self.evaluate(validation_data)} / {n_validation}") # show performance on validation data
            else:
                print(f"Epoch {j} complete!")

    def update_mini_batch(self, X, Y, eta, lmbda):
        """Matrix based update_mini_batch()"""
        grad_b, grad_w = self.backprop(X,Y) # gradient for training example (x,y)
        m = X.shape[1]
        self.weights = [w*(1-lmbda) - (eta/m)*gw for w,gw in zip(self.weights,grad_w)] # gradient descent (weights)
        self.biases = [b - (eta/m)*gb for b,gb in zip(self.biases,grad_b)] # gradient descent (biases)

    def backprop(self,X,Y):
        """Returns a gradient of the cost function."""
        grad_w = [np.zeros(w.shape) for w in self.weights]
        grad_b = [np.zeros(b.shape) for b in self.biases]

        # Feedforward
        a = X # current layer (for each example)
        activations = [X] # activations of each layer (for each example)
        zs = [] # z vectors of each layer 

        for b,w in zip(self.biases,self.weights):
            z = np.dot(w,a)+b # Next layer
            zs.append(z)
            a = sigmoid(z)
            activations.append(a)

        # Backward pass

        delta = self.cost.delta(zs[-1],activations[-1], Y)
        grad_b[-1] = np.sum(delta,axis=1,keepdims=True)
        grad_w[-1] = np.dot(delta,activations[-2].transpose()) # issue here

        for l in range(2,self.num_layers):
            z = zs[-l]
            sp = sigmoid_prime(z)
            delta = np.dot(self.weights[-l+1].transpose(), delta) * sp
            grad_b[-l] = np.sum(delta,axis=1,keepdims=True)
            grad_w[-l] = np.dot(delta,activations[-l-1].transpose())
        return (grad_b,grad_w)
    
    
    def evaluate(self,validation_data):
        """Returns the number of correct answers found by the neural network"""
        results = [(np.argmax(self.feedforward(x)),y) for x,y in validation_data]
        return sum(int(x == y) for x,y in results)