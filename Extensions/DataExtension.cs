using Newtonsoft.Json;
using System;
using System.Collections.Generic;
using System.Data;
using System.Linq;
using System.Numerics;
using System.Reflection.Metadata.Ecma335;
using System.Text;
using System.Threading.Tasks;
using TensorflowSDK.Helper;
using TensorflowSDK.Models;

namespace TensorflowSDK.Extensions
{
    public static class Extension
    {
        public static T Out<T>(this T obj, out T value)
        {
            value = obj;
            return obj;
        }

        public static Dictionary<string, string> GetFilesAndParentDirs(string rootPath)
        {
            var fileDict = new Dictionary<string, string>();
            foreach (var filePath in Directory.GetFiles(rootPath, "*.*", SearchOption.AllDirectories))
            {
                string fileName = Path.GetFileName(filePath);
                string? parentDir = Path.GetDirectoryName(filePath);
                if (parentDir == null) { continue; }
                fileDict[fileName] = parentDir;
            }
            return fileDict;
        }



        public static string ConvertToCsv<T>(List<T> tuples)
        {
            if (tuples == null || tuples.Count == 0)
            {
                return string.Empty;
            }

            var csvBuilder = new StringBuilder();
            var properties = typeof(T).GetProperties();

            // Add rows
            foreach (var tuple in tuples)
            {
                foreach (var property in properties)
                {
                    JsonConvert.SerializeObject(tuple);
                }
            }

            return csvBuilder.ToString();
        }
        public static IEnumerable<IEnumerable<T>> ReadCsvToList<T>(string filePath, bool hasHeader) where T : IParsable<T>
        {
            var lines = File.ReadAllLines(filePath);
            if (hasHeader) lines = lines.Skip(1).ToArray();
            foreach (var line in lines)
            {
                var k = line.Split(",");
                List<T> values = new List<T>();
                foreach (var item in k)
                {
                    if (T.TryParse(item, null, out T? ited)) values.Add(ited);
                    else throw new Exception("Data is corrupted", new(item.ToString()));
                }
                yield return values;
            }
        }
        public static List<List<string>> ReadCsvToList(string filePath, bool hasHeader)
        {
            var lines = File.ReadAllLines(filePath);
            if (hasHeader) lines = lines.Skip(1).ToArray();

            var result = new List<List<string>>();

            foreach (var line in lines)
            {
                var k = line.Split(",");
                List<string> values = new List<string>();
                foreach (var item in k)
                {
                    values.Add(item);
                }
                result.Add(values);
            }
            return result;
        }

        public static float maxmove = 0.8f;
        public static float calcMovement(string start, string end)
        {
            // Parse the input strings into floats
            float.TryParse(start, out float s);
            float.TryParse(end, out float e);

            return calcMovement(s,e);
        }
        public static float calcMovement(float s, float e)
        {
            float d = s / e;
            float a = e / s;

            // Check if the start value is zero to avoid division by zero
            if (s == 0)
            {
                throw new ArgumentException("Start value cannot be zero.");

            }
            float? movement;
            movement = ((((e / s) - 1) * 100) / maxmove);

            if (movement < -1 || movement > 1)
            {
                Console.WriteLine("error");
            }
            //movement = Math.Clamp(movement, -1, 1);
            return (float)movement.ScaleThisB(); // This will now return a value between -1 and 1
        }
        public static float calcMovementNoScaling(float s, float e)
        {
            float d = s / e;
            float a = e / s;

            if (s == 0)
            {
                throw new ArgumentException("Start value cannot be zero.");

            }
            float? movement;
            movement = ((((e / s) - 1) * 100));
            return (float)movement; // This will now return a value between -1 and 1
        }
        public static float calcEnd(float start, float movement)
        {
            // Ensure that the movement is clamped between -1 and 1
            movement = Math.Clamp(movement, -1, 1);

            // Calculate the end value based on the start value and movement percentage
            float end = start * (1 + ((movement * maxmove) / 100)); // Adjusting for maxmove scaling
            return end;
        }

        public static CandleStick ConvertBack(CandleStick candle)
        {
            return new CandleStick()
            {
                High = ((candle.High.DescaleThisB() * maxmove) / 100) + 1,
                Low = ((candle.Low.DescaleThisB() * maxmove) / 100) + 1,
                Close = ((candle.Close.DescaleThisB() * maxmove) / 100) + 1,
                Spread = (int)(candle.Spread * 1000),
                Time = candle.Time,
            };
        }
        public static CandleStick ConvertBack(float[] candle)
        {
            return new CandleStick()
            {
                Time = candle[0],
                High = ((candle[1] * maxmove) / 100) + 1,
                Low = ((candle[2] * maxmove) / 100) + 1,
                Close = ((candle[3] * maxmove) / 100) + 1,
                Spread = (int)(candle[4]*1000),

            };
        }
        public static CandleStick PredToCandle(float[] candle)
        {
            return new CandleStick()
            {
                Time = candle[0],
                High = candle[1],
                Low = candle[2],
                Close = candle[3],
                Spread = (int)candle[4],

            };
        }

        public static InputTypeConverted Convert(InputDatav1 input)
        {
            if (input == null) return new();
            var featureList = new List<float>();
            foreach (var candle in input.Feature)
            {
                featureList.Add((float)candle.Time);
                featureList.Add((float)candle.High);
                featureList.Add((float)candle.Low);
                featureList.Add((float)candle.Close);
                featureList.Add(candle.Spread * 0.001f);
            }
            float[] featureArray = featureList.ToArray();

            // Prepare the Label array
            float[]? labelArray = null;
            labelArray = new float[5];
            labelArray[0] = (float)input.Label.Time;
            labelArray[1] = (float)input.Label.High;
            labelArray[2] = (float)input.Label.Low;
            labelArray[3] = (float)input.Label.Close;
            labelArray[4] = input.Label.Spread * 0.001f;

            // Return the converted object
            return new InputTypeConverted
            {
                X = featureArray,
                y = labelArray
            };
        }

        public static InputTypeConverted ConvertToClassification(InputDatav1 input)
        {
            if (input == null) return new();
            var featureList = new List<float>();
            int diff = input.Feature.Count - 499;
            float startingpriceOf499lengthPeriod = input.prices[diff].Close ?? 0;
            foreach ((var candle, int index) in input.Feature.Select((e,s) => (e,s)))
            {
                double[] doubles = input.prices.Select(x => (double)x.Close).ToArray()[..index];
                featureList.Add((float)candle.Time);
                featureList.Add((float)candle.High);
                featureList.Add((float)candle.Low);
                featureList.Add((float)candle.Close);
                featureList.Add(candle.Spread * 0.001f);
                if (index >= diff) featureList.Add((float)(calcMovementNoScaling(startingpriceOf499lengthPeriod, input.prices[index].Close ?? 0)));
                else featureList.Add((float)(0));
                featureList.Add((float)ForexDataHelper.CalculateRSI(doubles) * 0.01f);
                //featureList.Add((float)ForexDataHelper.CalculateBollingerBands(doubles).lower);
                //featureList.Add((float)ForexDataHelper.CalculateBollingerBands(doubles).middle);
                //featureList.Add((float)ForexDataHelper.CalculateBollingerBands(doubles).upper);
            }
            featureList = featureList.Prepend(0).Prepend(0).ToList();
            float[] fifthElements = featureList.Where((x, i) => i % 7 == 0).ToList().ConvertAll(x => (float)x).ToArray();

            fifthElements = ScalePositionVector(fifthElements).ToArray();
            var f = fifthElements.Max();
            var fd = fifthElements.Min();
            Stack<float> stack = new Stack<float>(fifthElements.Reverse()); 
            featureList = featureList.Select((x, i) => i % 7 == 0 ? (float)stack.Pop() : x).ToList();

            float[] featureArray = featureList.TakeLast(3493).ToArray();

            // Prepare the Label array
            float[]? labelArray = null;
            labelArray = new float[3];
            labelArray = input.Label.Close switch
            {
                > 0f => [1, 0],
                < 0f => [0, 1],
                _ => [0, 0]
            };

            // Return the converted object
            return new InputTypeConverted
            {
                X = featureArray,
                y = labelArray
            };
        }

        public static double ScaleThisB(this float? input)
        {
            return input switch
            {
                >0f => Math.Sqrt((double)input),
                <0f => Math.Sqrt((double)input * -1d) * -1d,
                _ => (double)input,
            }; 
        }
        public static float? DescaleThisB(this float? input)
        {
            return input switch
            {
                >0f => input * input,
                <0f => input * input * -1,
                _ => input,
            }; 
        }

        public static T[] ReplaceWithNext<T>(this T[] array, Func<T, bool> condition)
        {
            return array
                .Select((item, index) => condition(item) && index < array.Length - 1 ? array[index + 1] : item)
                .ToArray();
        }

        public static void WriteToFile(List<InputTypeConverted> sticks, string file)
        {
            using (StreamWriter writer = new StreamWriter(file))
            {
                foreach (var point in sticks)
                {
                    string jsonLine = JsonConvert.SerializeObject(point);
                    writer.WriteLine(jsonLine);
                }
            }
        }

        public static float[] ConvertSingle(List<CandleStick> floats)
        {
            var featureList = new List<float>();
            foreach (var candle in floats)
            {
                featureList.Add((float)candle.Time);
                featureList.Add((float)candle.High);
                featureList.Add((float)candle.Low);
                featureList.Add((float)candle.Close);
                featureList.Add(candle.Spread * 0.001f);
            }
            return featureList.ToArray();
        }

        public static IEnumerable<float> ScalePositionVector(this float[] values)
        {
            float max = Math.Max(Math.Abs(values.Min()), values.Max());
            foreach (var item in values)
            {
                yield return item / max;
            }
        }
    }
}
