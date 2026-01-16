from torchvision import datasets

dataset = datasets.ImageFolder("final/all_phases_dataset/train")
print("Class-to-Index Mapping:")
print(dataset.class_to_idx)
