import numpy as np
import matplotlib.pyplot as plt

# A sigmoid loss function
def loss(w,x,y):
    M=np.dot(w,x)*y
    return 2/(1+np.exp(M))

# A derivative of the sigmoid loss function by w
def df(w,x,y):
    M=np.dot(w,x)*y
    return -2*(1+np.exp(M))**(-2)*np.exp(M)*x*y

# A training set with 3 features
x_train =[[10, 50], [20, 30], [25, 30], [20, 60], [15, 70], [40, 40], [30, 45], [20, 45], [40, 30], [7, 35]]
x_train=[x+[1] for x in x_train]
x_train=np.array(x_train)
y_train = np.array([-1, 1, 1, -1, -1, 1, 1, -1, 1, -1])

n_train=len(x_train) # Size of the training set
w=[0.0, 0.0, 0.0] # Initial weights
nt=0.0005 # Convergence step for SGD
lm=0.01 # Forgetting rate
N=500 # Number of iterations for SGD

Q= np.mean([loss(x,w,y) for x,y in zip(x_train,y_train)])
Q_plot=[Q]

for i in range(N):
    k=np.random.randint(0, n_train-1) # a random index
    ek=loss(w, x_train[k], y_train[k]) # computing loss for a chosen vector
    w=w - nt * df(w, x_train[k], y_train[k]) # correcting weights by SGD
    Q= lm * ek + (1 - lm) * Q # updating the error term
    Q_plot.append(Q) # appending the error term to the plot

print(w)
print(Q_plot)

line_x = list(range(max(x_train[:, 0]))) # forming a graph of the separating line
line_y = [-x * w[0]/ w[1] - w[2] for x in line_x]

x_0= x_train[y_train == 1] # forming the points for the first class
x_1= x_train[y_train == -1] # forming the points for the second class

plt.scatter(x_0[:, 0], x_0[:, 1], color='red')
plt.scatter(x_1[:, 0], x_1[:, 1], color='blue')
plt.plot(line_x, line_y, color='green')

plt.xlim([0, 45])
plt.ylim([0, 75])
plt.ylabel("длина")
plt.xlabel("ширина")
plt.grid(True)
plt.show()
