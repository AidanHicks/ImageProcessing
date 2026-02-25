#include "Helper.h"
#include "EdgeDetection.h"
#include "EdgeDetection.cuh"
#include "Segmentation.h"
#include "Segmentation.cuh"

int main() {

	//EDGE DETECTION
	Mat baseCowImage = Helper::LoadImageGrayscale("C:\\Users\\MESH USER\\Desktop\\CS\\SampleImages\\animals.jpg");
	Mat baseFlowerImage = Helper::LoadImageGrayscale("C:\\Users\\MESH USER\\Desktop\\CS\\SampleImages\\edgeflower.jpg");
	//Base
	Mat cowEdgeDetected_base = BaseEdgeDetection(baseCowImage, cowEdgeDetected_base, 5, 1000);
	Mat flowerEdgeDetected_base = BaseEdgeDetection(baseFlowerImage, flowerEdgeDetected_base, 5, 1000);
	//OpenMP
	Mat cowEdgeDetected_openmp = BaseEdgeDetection(baseCowImage, cowEdgeDetected_openmp, 5, 1000);
	Mat flowerEdgeDetected_openmp = BaseEdgeDetection(baseFlowerImage, flowerEdgeDetected_openmp, 5, 1000);
	//CUDA
	//Mat cowEdgeDetected_cuda = RunEdgeDetectionKernel(baseCowImage, cowEdgeDetected_cuda, 5, 1000);
	//Mat flowerEdgeDetected_cuda = RunEdgeDetectionKernel(baseFlowerImage, flowerEdgeDetected_cuda, 5, 1000);

	imshow("Base", cowEdgeDetected_base);
	imshow("OpenMP", cowEdgeDetected_openmp);
	//imshow("CUDA", cowEdgeDetected_cuda);

	//SEGMENTATION


}