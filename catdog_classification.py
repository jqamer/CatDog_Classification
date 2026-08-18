import os
import pandas as pd
import torch
from torch.utils.data import random_split, DataLoader
from torchvision import datasets,transforms
import numpy as np
import torch.nn as nn
from sklearn.metrics import precision_score, recall_score, f1_score

from PIL import Image
import matplotlib.pyplot as plt

device= "cuda" if torch.cuda.is_available() else "cpu"
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
])
dataset = datasets.ImageFolder(
    root=r"C:\Projects\DNN\catdog_classification\PetImages",
    transform=transform
)
print(dataset.classes)
print(dataset.class_to_idx)
traincnt=int(0.7*len(dataset))
valcnt=int(0.15*len(dataset))
testcnt=len(dataset)-traincnt-valcnt

print("Train count:", traincnt)
print("Validation count:", valcnt)
print("Test count:", testcnt)

train_dataset,val_dataset,test_dataset=random_split(dataset,[traincnt,valcnt,testcnt], generator=torch.Generator().manual_seed(42))

train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
val_loader = DataLoader(val_dataset, batch_size=32, shuffle=False)
test_loader = DataLoader(test_dataset, batch_size=32, shuffle=False)


class catdog_classification(nn.Module):
    def __init__(self):
        super().__init__()
        self.cnnblock1=nn.Sequential(
            nn.Conv2d(in_channels=3,out_channels=32,kernel_size=3,padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2)
            )
        self.cnnblock2=nn.Sequential(
            nn.Conv2d(in_channels=32,out_channels=64,kernel_size=3,padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2)
            )
        self.cnnblock3=nn.Sequential(
            nn.Conv2d(in_channels=64,out_channels=128,kernel_size=3,padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2)
            )
        self.flatten=nn.Flatten()
        self.Relu=nn.ReLU()
        self.linear1=nn.Linear(in_features=128*28*28, out_features=64)
        self.linear2=nn.Linear(in_features=64, out_features=128)
        self.linear3=nn.Linear(in_features=128, out_features=2)  


    def forward(self,x):
        nt=self.cnnblock1(x)
        nt=self.cnnblock2(nt)
        nt=self.cnnblock3(nt)
        ntf=self.flatten(nt)
        ntf=self.linear1(ntf)
        ntf=self.Relu(ntf)
        ntf=self.linear2(ntf)
        ntf=self.Relu(ntf)
        return self.linear3(ntf)
model=catdog_classification().to(device)
loss=nn.CrossEntropyLoss()
optimizer=torch.optim.Adam(model.parameters(),lr=0.001)
num_epochs = 20
training_loss=[]
training_accuracy=[]
validation_loss=[]
validation_accuracy=[]

for epoch in range(num_epochs):
    running_loss = 0.0
    correct = 0
    total = 0
    model.train()
    for images,labels in train_loader:
        images,labels=images.to(device),labels.to(device)
        optimizer.zero_grad()
        output=model(images)
        loss_val=loss(output, labels)
        prediction=torch.argmax(output,dim=1)
        correct +=(prediction==labels).sum().item()
        total += len(labels)
        loss_val.backward()
        optimizer.step()
        running_loss += loss_val.item()
    epoch_loss = running_loss / len(train_loader)
    training_loss.append(epoch_loss)
    training_accuracy.append(correct/ total)
    running_loss = 0.0
    correct = 0
    total = 0
    model.eval()
    with torch.no_grad():
        for images,labels in val_loader:
            images,labels=images.to(device),labels.to(device)
            output=model(images)
            val_loss=loss(output,labels)
            prediction = torch.argmax(output, dim=1)
            correct +=(prediction==labels).sum().item()
            total +=len(labels)
            running_loss +=val_loss.item()
        epoch_val_loss=running_loss/ len(val_loader)
        validation_loss.append(epoch_val_loss)
        epoch_val_acc=correct/total
        validation_accuracy.append(epoch_val_acc)

    print(
    f"Epoch [{epoch+1}/{num_epochs}], "
    f"Loss: {epoch_loss:.4f}, "
    f"Validation Loss: {epoch_val_loss:.4f}, "
    f"Training Accuracy: {training_accuracy[-1] * 100:.2f}%,"
    f"Validation Accuracy: {validation_accuracy[-1] * 100:.2f}%"
    )

torch.save(model.state_dict(), "catdog_model.pth")
epochsv = range(1, num_epochs + 1)
plt.figure(figsize=(20,20))
plt.subplot(2,2,1)
plt.plot(epochsv, [x * 100 for x in training_accuracy])
plt.ylabel("Accuracy (%)")
plt.xlabel("Epoch")
plt.title("Accuracy")

plt.subplot(2,2,2)
plt.plot(epochsv, training_loss)
plt.ylabel("Loss")
plt.xlabel("Epoch")
plt.title("Loss")

plt.subplot(2,2,3)
plt.plot(epochsv, [x * 100 for x in validation_accuracy])
plt.ylabel("Val. Accuracy (%)")
plt.xlabel("Epoch")
plt.title("Accuracy")

plt.subplot(2,2,4)
plt.plot(epochsv, validation_loss)
plt.ylabel("Val. Loss")
plt.xlabel("Epoch")
plt.title("Loss")

plt.tight_layout()
plt.show()

savedmodel=catdog_classification().to(device)
savedmodel.load_state_dict(torch.load("catdog_model.pth",map_location=device))
test_accuracy=[]
test_precision=[]
test_recall=[]
test_correct=0
test_total=0
all_prediction=[]
all_labels=[]
savedmodel.eval()
with torch.no_grad():
    for images,labels in test_loader:
        images,labels=images.to(device),labels.to(device)
        output=savedmodel(images)
        prediction = torch.argmax(output, dim=1)
        all_prediction.extend(prediction.cpu().numpy())
        all_labels.extend(labels.cpu().numpy())
        test_correct +=(prediction==labels).sum().item()
        test_total +=len(labels)

#from sklearn.metrics import precision_score, recall_score, f1_score
precision=precision_score(all_labels,all_prediction)
recall=recall_score(all_labels,all_prediction)
f1score=f1_score(all_labels,all_prediction)
print(
    f"Accuracy score: {(test_correct/test_total)*100},"
    f"Precision Score:{precision},"
    f"Recall Score:{recall},"
    f"F1 Score:{f1score}"
)

    
    
    






