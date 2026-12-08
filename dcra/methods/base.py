"""Interface for adapters whose label access is controlled by the stream."""
from abc import ABC, abstractmethod


class BaseAdapter(ABC):
    @abstractmethod
    def predict(self, index, features):
        """Issue a prediction from observable features and released state."""

    @abstractmethod
    def observe(self, index, label):
        """Update from the verified label for an already-issued prediction."""

