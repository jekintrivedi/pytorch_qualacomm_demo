
import torch
import torch.nn as nn
import numpy as np
from typing import Dict, List, Tuple, Optional
import logging

class NeuralNetworkPruner:
    """
    Implementation of various neural network pruning techniques
    optimized for embedded deployment.
    """

    def __init__(self, model: nn.Module):
        self.model = model
        self.original_params = sum(p.numel() for p in model.parameters())

    def magnitude_based_pruning(self, sparsity: float = 0.5, 
                               layers_to_prune: Optional[List[str]] = None) -> Dict:
        """
        Prune weights based on their magnitude (smallest weights removed).

        Args:
            sparsity: Fraction of weights to prune (0.0 to 1.0)
            layers_to_prune: List of layer names to prune, None for all

        Returns:
            Pruning statistics dictionary
        """
        pruned_params = 0
        layer_stats = {}

        for name, module in self.model.named_modules():
            if isinstance(module, (nn.Conv2d, nn.Linear)):
                if layers_to_prune is None or name in layers_to_prune:
                    # Get weight tensor
                    weight = module.weight.data

                    # Calculate threshold based on magnitude
                    weight_abs = torch.abs(weight)
                    threshold = torch.quantile(weight_abs, sparsity)

                    # Create pruning mask
                    mask = weight_abs > threshold

                    # Apply pruning
                    module.weight.data *= mask.float()

                    # Statistics
                    total_weights = weight.numel()
                    pruned_weights = (~mask).sum().item()
                    pruned_params += pruned_weights

                    layer_stats[name] = {
                        'total_weights': total_weights,
                        'pruned_weights': pruned_weights,
                        'sparsity': pruned_weights / total_weights,
                        'threshold': threshold.item()
                    }

                    logging.info(f"Pruned {name}: {pruned_weights}/{total_weights} "
                               f"({pruned_weights/total_weights:.2%})")

        overall_sparsity = pruned_params / self.original_params

        return {
            'overall_sparsity': overall_sparsity,
            'pruned_parameters': pruned_params,
            'total_parameters': self.original_params,
            'layer_statistics': layer_stats
        }

    def structured_channel_pruning(self, sparsity: float = 0.3) -> Dict:
        """
        Prune entire channels based on L1 norm of filters.
        More hardware-friendly than unstructured pruning.

        Args:
            sparsity: Fraction of channels to prune

        Returns:
            Pruning statistics dictionary
        """
        pruned_channels = {}

        for name, module in self.model.named_modules():
            if isinstance(module, nn.Conv2d) and module.out_channels > 1:
                # Calculate L1 norm for each output channel
                weights = module.weight.data  # Shape: [out_channels, in_channels, H, W]
                channel_norms = torch.norm(weights.view(weights.size(0), -1), 
                                         p=1, dim=1)

                # Determine channels to prune
                num_channels_to_prune = int(sparsity * module.out_channels)
                if num_channels_to_prune > 0:
                    _, indices_to_prune = torch.topk(channel_norms, 
                                                   num_channels_to_prune, 
                                                   largest=False)

                    # Zero out pruned channels
                    module.weight.data[indices_to_prune] = 0
                    if module.bias is not None:
                        module.bias.data[indices_to_prune] = 0

                    pruned_channels[name] = {
                        'total_channels': module.out_channels,
                        'pruned_channels': num_channels_to_prune,
                        'pruned_indices': indices_to_prune.tolist()
                    }

                    logging.info(f"Structured pruning {name}: {num_channels_to_prune}/"
                               f"{module.out_channels} channels removed")

        return {'channel_pruning_stats': pruned_channels}

    def gradual_pruning(self, sparsity_schedule: List[float], 
                       fine_tune_epochs: int = 5) -> List[Dict]:
        """
        Gradual pruning with fine-tuning between pruning steps.

        Args:
            sparsity_schedule: List of sparsity levels to apply gradually
            fine_tune_epochs: Epochs to fine-tune after each pruning step

        Returns:
            List of pruning statistics for each step
        """
        results = []

        for step, sparsity in enumerate(sparsity_schedule):
            logging.info(f"Gradual pruning step {step + 1}: targeting {sparsity:.1%} sparsity")

            # Apply magnitude-based pruning
            stats = self.magnitude_based_pruning(sparsity)
            stats['pruning_step'] = step + 1
            stats['target_sparsity'] = sparsity

            # Here you would typically fine-tune the model
            # self._fine_tune_model(epochs=fine_tune_epochs)

            results.append(stats)

        return results

    def sensitivity_analysis(self, dataloader, criterion) -> Dict[str, float]:
        """
        Analyze sensitivity of each layer to pruning.

        Args:
            dataloader: Validation data loader
            criterion: Loss function

        Returns:
            Dictionary of layer sensitivities
        """
        self.model.eval()
        sensitivities = {}

        # Get baseline accuracy
        baseline_loss = self._evaluate_model(dataloader, criterion)

        for name, module in self.model.named_modules():
            if isinstance(module, (nn.Conv2d, nn.Linear)):
                # Temporarily prune 10% of weights
                original_weights = module.weight.data.clone()

                # Apply temporary pruning
                weight_abs = torch.abs(module.weight.data)
                threshold = torch.quantile(weight_abs, 0.1)
                mask = weight_abs > threshold
                module.weight.data *= mask.float()

                # Evaluate with pruned layer
                pruned_loss = self._evaluate_model(dataloader, criterion)
                sensitivity = (pruned_loss - baseline_loss) / baseline_loss

                sensitivities[name] = sensitivity

                # Restore original weights
                module.weight.data = original_weights

                logging.info(f"Layer {name} sensitivity: {sensitivity:.4f}")

        return sensitivities

    def _evaluate_model(self, dataloader, criterion) -> float:
        """Helper function to evaluate model performance."""
        total_loss = 0.0
        total_samples = 0

        with torch.no_grad():
            for data, target in dataloader:
                output = self.model(data)
                loss = criterion(output, target)
                total_loss += loss.item() * data.size(0)
                total_samples += data.size(0)

        return total_loss / total_samples

    def get_model_stats(self) -> Dict:
        """Get current model statistics."""
        total_params = 0
        non_zero_params = 0

        for param in self.model.parameters():
            total_params += param.numel()
            non_zero_params += torch.count_nonzero(param).item()

        sparsity = 1 - (non_zero_params / total_params)

        return {
            'total_parameters': total_params,
            'non_zero_parameters': non_zero_params,
            'overall_sparsity': sparsity,
            'compression_ratio': total_params / non_zero_params if non_zero_params > 0 else float('inf')
        }

class StructuredPruner:
    """
    Advanced structured pruning techniques that maintain model structure
    for better hardware compatibility.
    """

    def __init__(self, model: nn.Module):
        self.model = model

    def filter_pruning(self, importance_scores: Dict[str, torch.Tensor], 
                      pruning_ratio: float = 0.3) -> Dict:
        """
        Prune entire filters based on importance scores.

        Args:
            importance_scores: Dictionary of importance scores for each layer
            pruning_ratio: Fraction of filters to prune

        Returns:
            Pruning statistics
        """
        pruning_stats = {}

        for name, module in self.model.named_modules():
            if isinstance(module, nn.Conv2d) and name in importance_scores:
                scores = importance_scores[name]
                num_filters = module.out_channels
                num_to_prune = int(num_filters * pruning_ratio)

                if num_to_prune > 0:
                    # Get indices of least important filters
                    _, indices_to_prune = torch.topk(scores, num_to_prune, largest=False)

                    # Create new module with reduced channels
                    new_out_channels = num_filters - num_to_prune
                    new_conv = nn.Conv2d(
                        module.in_channels,
                        new_out_channels,
                        module.kernel_size,
                        module.stride,
                        module.padding,
                        module.dilation,
                        module.groups,
                        module.bias is not None
                    )

                    # Copy weights excluding pruned filters
                    keep_indices = [i for i in range(num_filters) if i not in indices_to_prune]
                    new_conv.weight.data = module.weight.data[keep_indices]

                    if module.bias is not None:
                        new_conv.bias.data = module.bias.data[keep_indices]

                    # Replace module in model (this is simplified - actual implementation needs proper handling)
                    pruning_stats[name] = {
                        'original_channels': num_filters,
                        'pruned_channels': num_to_prune,
                        'remaining_channels': new_out_channels,
                        'pruning_ratio': num_to_prune / num_filters
                    }

                    logging.info(f"Filter pruning {name}: {num_to_prune}/{num_filters} filters removed")

        return pruning_stats

    def block_pruning(self, block_importance: Dict[str, float], 
                     pruning_ratio: float = 0.2) -> Dict:
        """
        Prune entire blocks or layers based on importance.

        Args:
            block_importance: Dictionary of block importance scores
            pruning_ratio: Fraction of blocks to prune

        Returns:
            Block pruning statistics
        """
        # Sort blocks by importance
        sorted_blocks = sorted(block_importance.items(), key=lambda x: x[1])
        num_blocks_to_prune = int(len(sorted_blocks) * pruning_ratio)

        blocks_to_prune = [name for name, _ in sorted_blocks[:num_blocks_to_prune]]

        pruning_stats = {
            'total_blocks': len(sorted_blocks),
            'pruned_blocks': num_blocks_to_prune,
            'pruned_block_names': blocks_to_prune
        }

        # In practice, you would modify the model architecture here
        for block_name in blocks_to_prune:
            logging.info(f"Pruning block: {block_name}")

        return pruning_stats

# Example usage
def demonstrate_pruning():
    from ..models.cnn_model import EfficientCNN

    # Load model
    model = EfficientCNN(num_classes=10)
    pruner = NeuralNetworkPruner(model)

    print("Original model stats:")
    print(pruner.get_model_stats())

    # Apply magnitude-based pruning
    print("\nApplying magnitude-based pruning (50% sparsity)...")
    stats = pruner.magnitude_based_pruning(sparsity=0.5)
    print(f"Overall sparsity achieved: {stats['overall_sparsity']:.2%}")

    # Apply structured channel pruning
    print("\nApplying structured channel pruning (30% channels)...")
    channel_stats = pruner.structured_channel_pruning(sparsity=0.3)

    print("\nFinal model stats:")
    print(pruner.get_model_stats())

if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    demonstrate_pruning()
