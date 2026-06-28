# Multi-Frequency Patch Concatenation Plan

## **Objective**
Concatenate new multi-frequency patches while maintaining the same ordering pattern as existing concatenated files.

## **Discovered Pattern**
- **Simulation 1**: starts at index **12,800**
- **Simulation 2**: starts at index **26,880** 
- **Simulation 3**: starts at index **40,960**
- **Simulation 4**: starts at index **54,400** (predicted)
- **Simulation 5**: starts at index **67,840** (predicted)

**Pattern**: Exactly **14,080 patches** (11 simulations × 1,280 patches) between each target simulation.

## **Concatenation Strategy**

### **Option 1: Preserve Existing Pattern (Recommended)**
1. **Load existing concatenated arrays** as the base
2. **Insert new multi-frequency patches** at the correct indices
3. **Maintain the interspersed ordering** where target simulations are separated by 11 other simulations

### **Option 2: Create New Sequential Arrays**
1. **Process all simulations sequentially** (0, 1, 2, 3, ..., 150)
2. **Create new concatenated arrays** with proper ordering
3. **Update downstream code** to use new indices

## **Implementation Plan**

### **Step 1: Create Concatenation Script**
```python
def concatenate_multi_freq_patches():
    # Load existing concatenated arrays
    existing_small = np.load('/tigress/hshao/DustFilaments_data/concatenated_patches/concatenated_all_patches_small.npy')
    existing_large = np.load('/tigress/hshao/DustFilaments_data/concatenated_patches/concatenated_all_patches_large.npy')
    
    # Define the pattern indices
    sim_indices = {
        1: 12800,
        2: 26880, 
        3: 40960,
        4: 54400,
        5: 67840,
        # ... continue pattern for all simulations
    }
    
    # For each frequency (95, 145, 220, 270 GHz)
    for freq in [95, 145, 220, 270]:
        # Load new multi-frequency patches
        new_patches = np.load(f'sim0-150_freq{freq}_all_patches.npy')
        
        # Insert into existing arrays at correct positions
        # (Implementation details to be filled)
```

### **Step 2: Handle Multiple Frequencies**
- **Option A**: Create separate concatenated arrays for each frequency
- **Option B**: Create 4D arrays with frequency as an additional dimension
- **Option C**: Interleave frequencies (sim1_f95, sim1_f145, sim1_f220, sim1_f270, sim2_f95, ...)

### **Step 3: Update Global Statistics**
- Recompute global pixel statistics for each frequency
- Save statistics in format expected by UNet model

## **Key Considerations**

1. **Memory Management**: Large arrays may require chunked processing
2. **Index Mapping**: Maintain clear mapping between simulation numbers and array indices
3. **Backward Compatibility**: Ensure existing code can still access patches correctly
4. **File Organization**: Decide on naming convention for multi-frequency files

## **Recommended Approach**

**Use Option 1** (preserve existing pattern) because:
- Maintains compatibility with existing code
- Preserves the established index mapping
- Allows gradual migration to multi-frequency data
- Reduces risk of breaking existing workflows

## **Next Steps**

1. Complete multi-frequency patch generation for all simulations
2. Create concatenation script following this plan
3. Test with small subset before full concatenation
4. Update downstream analysis code as needed
