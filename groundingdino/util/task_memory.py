import torch


def singleton(cls):
    instances = {}

    def get_instance(*args, **kwargs):
        if cls not in instances:
            instances[cls] = cls(*args, **kwargs)
        return instances[cls]

    return get_instance


@singleton
class TaskMemory:
    def __init__(self):
        self._current_classes = []
        self._modules = {}
        self._memory = {}
        self._registered_instances = []
        self._class_counter = {}
        self.current_task = None
        self.is_warm_up = True
        self.task_index = 0
        self.task_mapping = None

    def get_classes(self):
        assert self._current_classes, "Please set self._current_classes before getting them"
        return self._current_classes

    def set_classes(self, classes):
        self._current_classes = classes

    def get_modules(self, layer_id):
        if layer_id not in self._modules:
            return {}
        return self._modules[layer_id]

    def set_counter(self, classes):
        if not self._class_counter:
            for c in classes:
                self._class_counter[c] = 0

    def add_counter(self, classes):
        if self.is_warm_up:
            return
        for c in classes:
            self._class_counter[c[6:]] += 1

    @torch.no_grad()
    def save_modules(self):
        modules_snapshot = list(self._registered_instances)
        for m in modules_snapshot:
            if m.layer_name not in self._modules:
                self._modules[m.layer_name] = {}
            for curr_class in m.per_class_lora_A.keys():
                self._modules[m.layer_name][curr_class] = [m.per_class_lora_A[curr_class]]
                self.set_memory("B_shared", m.layer_name, m.shared_lora_b.detach().clone())
        self._registered_instances = []
        return modules_snapshot

    @torch.no_grad()
    def apply_merged_B_to_modules(self, modules):
        for m in modules:
            merged = self.get_memory("B_shared", m.layer_name)
            if merged is None or not hasattr(m, "shared_lora_b"):
                continue
            m.shared_lora_b.data.copy_(merged.to(device=m.shared_lora_b.device, dtype=m.shared_lora_b.dtype))

    @torch.no_grad()
    def merge_B(self):
        if any(k.startswith("B_prev_task") for k in self._memory):
            lambda_b_marouf = 0.7
            for key in list(self._memory.keys()):
                if key.startswith("B_shared"):
                    suffix = key[len("B_shared"):]
                    prev_task_key = "B_prev_task" + suffix
                    assert prev_task_key in self._memory, f"{prev_task_key} non trovato in self._memory"
                    self._memory[key] = (
                        (1 - lambda_b_marouf) * self._memory[prev_task_key]
                        + lambda_b_marouf * self._memory[key]
                    )

    def set_memory(self, key, layer_name, value):
        assert isinstance(value, torch.Tensor), f"Value must be a tensor, but got {type(value)}"
        self._memory[key + layer_name] = value

    def get_memory(self, key, layer_name):
        return self._memory.get(key + layer_name, None)

    def end_task(self):
        modules_snapshot = self.save_modules()
        self.merge_B()
        self.apply_merged_B_to_modules(modules_snapshot)
        self.is_warm_up = True
        self.task_index += 1

    def enable_per_class(self):
        self.is_warm_up = False
        for m in self._registered_instances:
            m.enable_per_class(self.current_task)

    def register_module(self, instance):
        self._registered_instances.append(instance)
