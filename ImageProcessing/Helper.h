#pragma once
#include <vector>
#include <string>
#include <fstream>
#include <opencv2/opencv.hpp>

using namespace std;
using namespace cv;

class Helper {
public:
    static void SaveCSV(const vector<long>& durations, string fileName);
    static Mat LoadImageGrayscale(string filePath);
    static Mat LoadImageColor(string filePath);
    static Mat LoadEdgeImage(Mat baseImage);
    static Mat LoadSegImage(Mat baseImage);
    static void DisplayImage(string imgName, Mat img);
    static void PrintAverageAcrossBlocks(vector<long> timings, int numBlocks);
    static void PrintCompletedBlock(int blockNum, int timingsPerBlock, int blockTime);
};