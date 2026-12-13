from detection.animal_classifier import SpeciesDatabase, normalize

db = SpeciesDatabase()


def test_database_loads_and_has_all_diets():
    diets = {s["diet"] for s in db.species}
    assert diets == {"carnivore", "herbivore", "omnivore"}
    assert len(db.species) >= 35


def test_required_species_are_mapped_correctly():
    for name in ["lion", "tiger", "leopard", "cheetah", "wolf", "fox", "hyena", "crocodile", "jaguar", "polar bear"]:
        assert db.diet_of(name) == "carnivore", name
    for name in ["elephant", "deer", "giraffe", "zebra", "horse", "cow", "goat", "sheep", "rabbit", "rhinoceros", "buffalo"]:
        assert db.diet_of(name) == "herbivore", name
    for name in ["brown bear", "wild boar", "raccoon", "monkey"]:
        assert db.diet_of(name) == "omnivore", name


def test_aliases_and_open_images_names():
    assert db.diet_of("Jaguar (Animal)") == "carnivore"
    assert db.diet_of("Cattle") == "herbivore" and db.lookup("Cattle")["key"] == "cow"
    assert db.diet_of("polar_bear") == "carnivore"
    assert normalize("  Brown-Bear ") == "brown bear"


def test_unknown_species_is_not_guessed():
    assert db.diet_of("unicorn") == "unknown"
    assert db.lookup("unicorn") is None
    assert db.unmapped_classes(["lion", "unicorn"]) == ["unicorn"]


def test_supported_keys_only_reflect_model_classes():
    keys = db.supported_keys(["lion", "Cattle", "unicorn"])
    assert keys == {"lion", "cow"}
    assert "tiger" not in keys   # not claimed unless the model has it


def test_generic_bear_is_omnivore_not_carnivore():
    assert db.diet_of("bear") == "omnivore"
