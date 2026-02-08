"""
Task 3: Matrix Operations Tool
Author: SNEHIL SOMANJAY
Date: January 2026

Interactive tool for matrix operations using NumPy
"""

import numpy as np
import sys

class MatrixTool:
    def __init__(self):
        self.matrix_a = None
        self.matrix_b = None
    
    def print_header(self, title):
        print("\n" + "=" * 80)
        print(f"{title:^80}")
        print("=" * 80)
    
    def print_matrix(self, matrix, name="Matrix"):
        print(f"\n{name}:")
        print("-" * 40)
        if matrix.ndim == 1:
            print(matrix)
        else:
            for row in matrix:
                print("  ", end="")
                for val in row:
                    print(f"{val:8.2f}", end=" ")
                print()
        print("-" * 40)
    
    def input_matrix(self, name="A"):
        print(f"\nEnter Matrix {name}:")
        print("-" * 40)
        
        while True:
            try:
                rows = int(input(f"Number of rows: "))
                cols = int(input(f"Number of columns: "))
                
                if rows <= 0 or cols <= 0:
                    print("Rows and columns must be positive!")
                    continue
                
                print(f"\nEnter elements row by row (space-separated):")
                matrix_data = []
                
                for i in range(rows):
                    while True:
                        try:
                            row_input = input(f"Row {i+1}: ").strip()
                            row_values = [float(x) for x in row_input.split()]
                            
                            if len(row_values) != cols:
                                print(f"Need {cols} values, got {len(row_values)}. Try again.")
                                continue
                            
                            matrix_data.append(row_values)
                            break
                        except ValueError:
                            print("Invalid input! Enter numbers separated by spaces.")
                
                matrix = np.array(matrix_data)
                self.print_matrix(matrix, f"Matrix {name}")
                
                confirm = input("\nIs this correct? (y/n): ").strip().lower()
                if confirm == 'y':
                    return matrix
                else:
                    print("\nLet's try again...")
                    
            except ValueError:
                print("Invalid input! Enter valid numbers.")
    
    def addition(self):
        self.print_header("MATRIX ADDITION")
        
        print("\nNote: Matrices must have same dimensions")
        
        self.matrix_a = self.input_matrix("A")
        self.matrix_b = self.input_matrix("B")
        
        if self.matrix_a.shape != self.matrix_b.shape:
            print("\nERROR: Different dimensions!")
            print(f"   Matrix A: {self.matrix_a.shape}")
            print(f"   Matrix B: {self.matrix_b.shape}")
            return
        
        result = np.add(self.matrix_a, self.matrix_b)
        
        print("\n" + "RESULT".center(80, "="))
        self.print_matrix(self.matrix_a, "A")
        print("\n" + "  +".center(80))
        self.print_matrix(self.matrix_b, "B")
        print("\n" + "  =".center(80))
        self.print_matrix(result, "A + B")
        print("\nDone!")
    
    def subtraction(self):
        self.print_header("MATRIX SUBTRACTION")
        
        print("\nNote: Matrices must have same dimensions")
        
        self.matrix_a = self.input_matrix("A")
        self.matrix_b = self.input_matrix("B")
        
        if self.matrix_a.shape != self.matrix_b.shape:
            print("\nERROR: Different dimensions!")
            print(f"   Matrix A: {self.matrix_a.shape}")
            print(f"   Matrix B: {self.matrix_b.shape}")
            return
        
        result = np.subtract(self.matrix_a, self.matrix_b)
        
        print("\n" + "RESULT".center(80, "="))
        self.print_matrix(self.matrix_a, "A")
        print("\n" + "  -".center(80))
        self.print_matrix(self.matrix_b, "B")
        print("\n" + "  =".center(80))
        self.print_matrix(result, "A - B")
        print("\nDone!")
    
    def multiplication(self):
        self.print_header("MATRIX MULTIPLICATION")
        
        print("\nNote: Columns of A must equal rows of B")
        
        self.matrix_a = self.input_matrix("A")
        self.matrix_b = self.input_matrix("B")
        
        if self.matrix_a.shape[1] != self.matrix_b.shape[0]:
            print("\nERROR: Invalid dimensions!")
            print(f"   Matrix A: {self.matrix_a.shape}")
            print(f"   Matrix B: {self.matrix_b.shape}")
            print(f"   A cols ({self.matrix_a.shape[1]}) must equal B rows ({self.matrix_b.shape[0]})")
            return
        
        result = np.matmul(self.matrix_a, self.matrix_b)
        
        print("\n" + "RESULT".center(80, "="))
        self.print_matrix(self.matrix_a, "A")
        print("\n" + "  x".center(80))
        self.print_matrix(self.matrix_b, "B")
        print("\n" + "  =".center(80))
        self.print_matrix(result, "A x B")
        print(f"\nResult dimensions: {result.shape[0]} x {result.shape[1]}")
        print("\nDone!")
    
    def transpose(self):
        self.print_header("MATRIX TRANSPOSE")
        
        print("\nTranspose swaps rows and columns")
        
        self.matrix_a = self.input_matrix("A")
        
        result = np.transpose(self.matrix_a)
        
        print("\n" + "RESULT".center(80, "="))
        self.print_matrix(self.matrix_a, "Original A")
        print("\n" + "  Transpose".center(80))
        self.print_matrix(result, "A^T")
        print(f"\nOriginal: {self.matrix_a.shape[0]} x {self.matrix_a.shape[1]}")
        print(f"Transposed: {result.shape[0]} x {result.shape[1]}")
        print("\nDone!")
    
    def determinant(self):
        self.print_header("MATRIX DETERMINANT")
        
        print("\nDeterminant only for square matrices")
        
        self.matrix_a = self.input_matrix("A")
        
        if self.matrix_a.shape[0] != self.matrix_a.shape[1]:
            print("\nERROR: Matrix must be square!")
            print(f"   Your matrix: {self.matrix_a.shape[0]} x {self.matrix_a.shape[1]}")
            return
        
        det = np.linalg.det(self.matrix_a)
        
        print("\n" + "RESULT".center(80, "="))
        self.print_matrix(self.matrix_a, "A")
        print(f"\nDeterminant: {det:.6f}")
        
        # interpretation
        print("\nWhat this means:")
        if abs(det) < 1e-10:
            print("   - Determinant ≈ 0: Matrix is singular (non-invertible)")
        elif det > 0:
            print("   - Determinant > 0: Matrix is invertible")
        else:
            print("   - Determinant < 0: Matrix is invertible (reversed)")
    
    def additional_ops(self):
        self.print_header("ADDITIONAL OPERATIONS")
        
        self.matrix_a = self.input_matrix("A")
        
        print("\n" + "MATRIX PROPERTIES".center(80, "="))
        
        # shape
        print(f"\n1. SHAPE:")
        print(f"   Dimensions: {self.matrix_a.shape[0]} x {self.matrix_a.shape[1]}")
        
        # rank
        rank = np.linalg.matrix_rank(self.matrix_a)
        print(f"\n2. RANK:")
        print(f"   Rank: {rank}")
        
        # trace (for square matrices)
        if self.matrix_a.shape[0] == self.matrix_a.shape[1]:
            trace = np.trace(self.matrix_a)
            print(f"\n3. TRACE (diagonal sum):")
            print(f"   Trace: {trace:.6f}")
        
        # sum
        total = np.sum(self.matrix_a)
        print(f"\n4. SUM:")
        print(f"   Total: {total:.6f}")
        
        # mean
        mean = np.mean(self.matrix_a)
        print(f"\n5. MEAN:")
        print(f"   Average: {mean:.6f}")
        
        # max/min
        max_val = np.max(self.matrix_a)
        min_val = np.min(self.matrix_a)
        print(f"\n6. MAX/MIN:")
        print(f"   Maximum: {max_val:.6f}")
        print(f"   Minimum: {min_val:.6f}")
        
        # inverse (for square matrices)
        if self.matrix_a.shape[0] == self.matrix_a.shape[1]:
            det = np.linalg.det(self.matrix_a)
            if abs(det) > 1e-10:
                inverse = np.linalg.inv(self.matrix_a)
                print(f"\n7. INVERSE:")
                self.print_matrix(inverse, "A^(-1)")
            else:
                print(f"\n7. INVERSE:")
                print("   Cannot compute - determinant is 0")
        
        print("\nDone!")
    
    def demo(self):
        self.print_header("DEMO MODE")
        
        print("\nShowing predefined examples...")
        
        # demo matrices
        a = np.array([[1, 2, 3], [4, 5, 6], [7, 8, 9]])
        b = np.array([[9, 8, 7], [6, 5, 4], [3, 2, 1]])
        
        print("\n" + "DEMO MATRICES".center(80, "="))
        self.print_matrix(a, "A")
        self.print_matrix(b, "B")
        
        # addition
        print("\n" + "ADDITION".center(80, "="))
        self.print_matrix(np.add(a, b), "A + B")
        
        # subtraction
        print("\n" + "SUBTRACTION".center(80, "="))
        self.print_matrix(np.subtract(a, b), "A - B")
        
        # multiplication
        print("\n" + "MULTIPLICATION".center(80, "="))
        self.print_matrix(np.matmul(a, b), "A x B")
        
        # transpose
        print("\n" + "TRANSPOSE".center(80, "="))
        self.print_matrix(np.transpose(a), "A^T")
        
        # determinant
        print("\n" + "DETERMINANT".center(80, "="))
        print(f"det(A) = {np.linalg.det(a):.6f}")
        
        print("\nDemo done!")
    
    def show_menu(self):
        print("\n" + "=" * 80)
        print("MATRIX OPERATIONS TOOL")
        print("=" * 80)
        print("\nSelect operation:")
        print("  1. Addition (A + B)")
        print("  2. Subtraction (A - B)")
        print("  3. Multiplication (A x B)")
        print("  4. Transpose (A^T)")
        print("  5. Determinant (det(A))")
        print("  6. Additional Operations")
        print("  7. Demo Mode")
        print("  8. Exit")
        print("-" * 80)
    
    def run(self):
        print("\n" + "=" * 80)
        print("WELCOME TO MATRIX OPERATIONS TOOL")
        print("=" * 80)
        print("\nPerform various matrix operations using NumPy")
        
        while True:
            self.show_menu()
            
            try:
                choice = input("\nYour choice (1-8): ").strip()
                
                if choice == '1':
                    self.addition()
                elif choice == '2':
                    self.subtraction()
                elif choice == '3':
                    self.multiplication()
                elif choice == '4':
                    self.transpose()
                elif choice == '5':
                    self.determinant()
                elif choice == '6':
                    self.additional_ops()
                elif choice == '7':
                    self.demo()
                elif choice == '8':
                    print("\n" + "=" * 80)
                    print("Thanks for using Matrix Tool!")
                    print("=" * 80)
                    sys.exit(0)
                else:
                    print("\nInvalid choice! Pick 1-8.")
                
                cont = input("\n\nPress Enter to continue or 'q' to quit: ").strip().lower()
                if cont == 'q':
                    print("\n" + "=" * 80)
                    print("Thanks for using Matrix Tool!")
                    print("=" * 80)
                    sys.exit(0)
                    
            except KeyboardInterrupt:
                print("\n\n" + "=" * 80)
                print("Thanks for using Matrix Tool!")
                print("=" * 80)
                sys.exit(0)
            except Exception as e:
                print(f"\nError: {str(e)}")
                print("Please try again.")

# main
if __name__ == "__main__":
    tool = MatrixTool()
    tool.run()
