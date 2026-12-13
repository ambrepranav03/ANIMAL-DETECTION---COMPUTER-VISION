"""Animal classes requested from Open Images V7 (CC BY 2.0 images, CC BY 4.0 annotations).

Not every wanted class exists in Open Images. download_dataset.py checks the real
class list at run time, downloads what exists and prints what is missing.
For missing species (e.g. wolf, hyena, crocodile, buffalo, wild boar) add images from another
YOLO-format dataset and merge it (see README > Dataset setup).
"""
WANTED_CLASSES = [
    # carnivores
    "Lion", "Tiger", "Leopard", "Cheetah", "Jaguar (Animal)", "Fox", "Polar bear", "Lynx", "Cat",
    "Wolf", "Hyena", "Crocodile",
    # herbivores
    "Elephant", "Giraffe", "Zebra", "Deer", "Horse", "Cattle", "Goat", "Sheep", "Rabbit",
    "Rhinoceros", "Camel", "Kangaroo", "Hippopotamus", "Antelope", "Bison", "Panda",
    # omnivores
    "Brown bear", "Raccoon", "Monkey", "Pig", "Dog",
]
