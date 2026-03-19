import os
from PIL import Image
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Dataset, SubsetRandomSampler
from torchvision.datasets import ImageFolder
from torchvision import transforms

from core.reporter import Reporter
from core.RgbHsvGrayTrasnform import RGBHSVGrayTransform


class GlobalImageFolderDataset(Dataset):
    def __init__(self, samples, classes, class_to_idx, transform=None):
        """
        samples: list of (img_path, global_label)
        """
        self.samples = samples
        self.classes = classes
        self.class_to_idx = class_to_idx
        self.transform = transform

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        img_path, label = self.samples[idx]
        image = Image.open(img_path).convert("RGB")

        if self.transform is not None:
            image = self.transform(image)

        return image, label


class Fruit360DataLoader:
    def __init__(self, root_dirs, img_size=(100, 100), debug_output_dir=None):
        if isinstance(root_dirs, str):
            root_dirs = [root_dirs]

        self.root_dirs = root_dirs
        self.img_size = img_size
        self.debug_output_dir = debug_output_dir

        self.dataset = None
        self.labels = None
        self.classes = None
        self.class_to_idx = None
        self.samples = None

    def _write_debug_files_after_load(self):
        if self.debug_output_dir is None:
            return

        Reporter.ensure_dir(self.debug_output_dir)

        class_support_path = os.path.join(
            self.debug_output_dir,
            "fruit360_class_support.csv"
        )
        Reporter.write_class_support_csv(
            csv_path=class_support_path,
            classes=self.classes,
            labels=self.labels
        )

        sample_preview_path = os.path.join(
            self.debug_output_dir,
            "fruit360_sample_preview.csv"
        )
        Reporter.write_sample_preview_csv(
            csv_path=sample_preview_path,
            samples=self.samples,
            classes=self.classes,
            max_rows=200
        )

        print(f"Saved class support summary to: {class_support_path}")
        print(f"Saved sample preview to: {sample_preview_path}")

    def _write_debug_files_after_split(self, train_idx, val_idx, test_idx):
        if self.debug_output_dir is None:
            return

        Reporter.ensure_dir(self.debug_output_dir)

        split_support_path = os.path.join(
            self.debug_output_dir,
            "fruit360_class_support_with_splits.csv"
        )
        Reporter.write_class_support_csv(
            csv_path=split_support_path,
            classes=self.classes,
            labels=self.labels,
            train_idx=train_idx,
            val_idx=val_idx,
            test_idx=test_idx
        )

        print(f"Saved split-aware class support summary to: {split_support_path}")

    def load_dataset(self):
        transform = transforms.Compose([
            transforms.Resize(self.img_size),
            transforms.ToTensor(),
            RGBHSVGrayTransform(),  # output: (4, H, W)
        ])

        folder_datasets = []
        all_class_names = set()

        for root in self.root_dirs:
            ds = ImageFolder(root=root)
            folder_datasets.append(ds)
            all_class_names.update(ds.classes)
            print(f"Scanned {len(ds)} images from {root}")

        classes = sorted(all_class_names)
        class_to_idx = {cls_name: idx for idx, cls_name in enumerate(classes)}

        all_samples = []

        for ds in folder_datasets:
            local_idx_to_class = {idx: cls_name for cls_name, idx in ds.class_to_idx.items()}

            for img_path, local_label in ds.samples:
                class_name = local_idx_to_class[local_label]
                global_label = class_to_idx[class_name]
                all_samples.append((img_path, global_label))

        self.dataset = GlobalImageFolderDataset(
            samples=all_samples,
            classes=classes,
            class_to_idx=class_to_idx,
            transform=transform
        )

        self.labels = [label for _, label in all_samples]
        self.classes = classes
        self.class_to_idx = class_to_idx
        self.samples = all_samples

        print(f"\nFound {len(self.dataset)} total images across {len(self.classes)} classes.")

        self._write_debug_files_after_load()

    def stratified_split(self, train_ratio=0.70, val_ratio=0.15, test_ratio=0.15):
        if self.dataset is None or self.labels is None:
            raise ValueError("Dataset not loaded. Call load_dataset() first.")

        if abs(train_ratio + val_ratio + test_ratio - 1.0) > 1e-8:
            raise ValueError("train_ratio + val_ratio + test_ratio must sum to 1.")

        indices = list(range(len(self.dataset)))
        labels = self.labels

        train_idx, temp_idx, train_y, temp_y = train_test_split(
            indices,
            labels,
            test_size=(1.0 - train_ratio),
            stratify=labels,
            random_state=42
        )

        test_fraction_of_temp = test_ratio / (val_ratio + test_ratio)

        val_idx, test_idx = train_test_split(
            temp_idx,
            test_size=test_fraction_of_temp,
            stratify=temp_y,
            random_state=42
        )

        print(f"Train: {len(train_idx)} images")
        print(f"Val:   {len(val_idx)} images")
        print(f"Test:  {len(test_idx)} images")

        self._write_debug_files_after_split(train_idx, val_idx, test_idx)

        train_sampler = SubsetRandomSampler(train_idx)
        val_sampler = SubsetRandomSampler(val_idx)
        test_sampler = SubsetRandomSampler(test_idx)

        return train_sampler, val_sampler, test_sampler


def load_fruit360(root_dirs, batch_size=32, img_size=(100, 100), num_workers=4, debug_output_dir=None):
    loader = Fruit360DataLoader(
        root_dirs=root_dirs,
        img_size=img_size,
        debug_output_dir=debug_output_dir
    )
    loader.load_dataset()

    train_sampler, val_sampler, test_sampler = loader.stratified_split()

    train_loader = DataLoader(
        loader.dataset,
        batch_size=batch_size,
        sampler=train_sampler,
        num_workers=num_workers,
        pin_memory=True
    )

    val_loader = DataLoader(
        loader.dataset,
        batch_size=batch_size,
        sampler=val_sampler,
        num_workers=num_workers,
        pin_memory=True
    )

    test_loader = DataLoader(
        loader.dataset,
        batch_size=batch_size,
        sampler=test_sampler,
        num_workers=num_workers,
        pin_memory=True
    )

    return train_loader, val_loader, test_loader, loader.classes
