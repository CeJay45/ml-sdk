using System;
using System.Collections.Concurrent;
using System.Collections.Generic;
using System.Linq;
using System.Security.Cryptography.X509Certificates;
using System.Text;
using System.Threading.Tasks;
using TensorflowSDK.Extensions;
using TensorflowSDK.Models;
using Numpy;
using Newtonsoft.Json;
using Python.Runtime;

namespace TensorflowSDK.Helper
{
    public static class ForexDataHelper
    {
        public static float progess = 0;
        public static EventHandler<float>? OnProgress { get; set; }

        public static async Task<List<InputDatav1>> LoadAndLabelData(string path = "E:\\AI Test Data\\EURUSD_M5.csv", int amount = 499)
        {
            progess = 0;
            List<List<string>> origin = Extension.ReadCsvToList(path, false).Take(40000).ToList();
            var newList = origin[amount..];
            List<InputDatav1> trainingData = new();

            for (int i = 0; i < newList.Count; i++)
            {
                InputDatav1 er = new();
                List<CandleStick> w = new();
                List<CandleStick> prices = new();

                for (int a = 0; a < amount; a++)
                {
                    CandleStick sd = new();
                    CandleStick daw = new();
                    _ = DateTime.TryParse(origin[i + a][0], out DateTime res);
                    sd.TimeStamp = res;
                    sd.Time = (float)((((int)res.DayOfWeek) * 0.1) + (0.001 * res.Hour) + (res.Minute * 0.00001));
                    sd.High = Extension.calcMovement(origin[i + a][1], origin[i + a][2]);
                    sd.Low = Extension.calcMovement(origin[i + a][1], origin[i + a][3]);
                    sd.Close = Extension.calcMovement(origin[i + a][1], origin[i + a][4]);
                    _ = int.TryParse(origin[i + a][5], out int res2);
                    sd.Spread = res2 * 0.001f;
                    if (float.TryParse(origin[i + a][4], out float close)) daw.Close = close;
                    if (float.TryParse(origin[i + a][3], out float high)) daw.Low = high;
                    if (float.TryParse(origin[i + a][2], out float low)) daw.High = low;
                    w.Add(sd);
                    prices.Add(daw);
                }
                er.Feature = w;
                er.prices = prices;

                CandleStick ka = new();
                _ = DateTime.TryParse(newList[i][0], out DateTime des);
                ka.TimeStamp = des;
                ka.Time = (float)((((int)des.DayOfWeek) * 0.1) + (0.001 * des.Hour) + (des.Minute * 0.00001));
                ka.High = Extension.calcMovement(newList[i][1], newList[i][2]);
                ka.Low = Extension.calcMovement(newList[i][1], newList[i][3]);
                ka.Close = Extension.calcMovement(newList[i][1], newList[i][4]);
                _ = int.TryParse(newList[i][5], out int spr);
                ka.Spread = spr * 0.001f;
                er.Label = ka;

                trainingData.Add(er);
                progess = (float)i / newList.Count;
                OnProgress?.Invoke(null, progess);
            }

            return trainingData;


        }
        public static async Task<List<CandleStick>> LoadDataMovement(string? path = null, int amount = 500)
        {
            amount = Math.Max(amount, 500);
            List<List<string>> origin = Extension.ReadCsvToList(path ?? "E:\\AI Test Data\\EURUSD_M5.csv", false).TakeLast(amount).ToList();
            List<CandleStick> w = new();


            for (int a = 0; a < amount; a++)
            {
                CandleStick sd = new();
                _ = DateTime.TryParse(origin[a][0], out DateTime res);
                sd.TimeStamp = res;
                sd.Time = (float)((((int)res.DayOfWeek) * 0.1) + (0.001 * res.Hour) + (res.Minute * 0.00001));
                sd.High = Extension.calcMovement(origin[a][1], origin[a][2]);
                sd.Low = Extension.calcMovement(origin[a][1], origin[a][3]);
                sd.Close = Extension.calcMovement(origin[a][1], origin[a][4]);
                _ = int.TryParse(origin[a][5], out int res2);
                sd.Spread = res2 * 0.001f;

                w.Add(sd);
                Console.WriteLine("loading...ddd");

            }
            return w;
        }
        public static async Task SaveToFIle(this ICollection<InputTypeConverted> inputs, string filename) => await SaveToFIle(filename, inputs);
        public static async Task SaveToFIle(string filename, ICollection<InputTypeConverted> inputs)
        {
            using (StreamWriter writer = new StreamWriter(filename))
            {
                foreach (var point in inputs)
                {
                    string jsonLine = JsonConvert.SerializeObject(point);
                    writer.WriteLine(jsonLine);
                }
            }

        }

        public static async Task<List<InputTypeConverted>> ConvertToMLTrainingData(List<InputDatav1> trainingData)
        {
            var realtrainingData = new List<InputTypeConverted>();

            foreach (var e in trainingData)
            {
                var convertedData = Extension.ConvertToClassification(e);
                if(convertedData.y.Any(x=>x == 1f)) realtrainingData.Add(convertedData); 
            }
            if (realtrainingData.Where(x => x.X.Any(y => y > 1f) || x.y.Any(y => y < -1f)).Out(out var k).Any() )
            {
                var d = realtrainingData.Max(x => x.X.Max());
                var f = realtrainingData.Max(x => x.y.Max());
                throw new Exception("ni");
            }
            return realtrainingData;
        }

        public static List<CandleStickEX> ToChartEntries(List<CandleStick> sticks, float startingPrice, DateTime? start = null)
        {
            DateTime _start = start ?? DateTime.Now;
            List<CandleStickEX> val = new();
            foreach (var item2 in sticks)
            {
                var item = Extension.ConvertBack(item2);
                val.Add(new()
                {
                    date = _start,
                    open = startingPrice,
                    High = startingPrice * item.High,
                    Low = startingPrice * item.Low,
                    Close = startingPrice * item.Close,
                }
                );
                _start = _start.AddMinutes(5);
                startingPrice = startingPrice * item.Close.Value;
            }

            return new(val);
        }

        public static async Task<List<CandleStickEX>> LoadControlData(string? path = null, int amount = 500)
        {
            amount = Math.Max(amount, 500);
            List<List<string>> origin = Extension.ReadCsvToList(path ?? "E:\\AI Test Data\\EURUSD_M5.csv", false);
            var newList = origin[amount..];
            List<CandleStickEX> w = new();
            for (int i = 0; i < amount; i++)
            {


                _ = DateTime.TryParse(origin[i][0], out DateTime res);
                _ = float.TryParse(origin[i][1], out float open);
                _ = float.TryParse(origin[i][2], out float low);
                _ = float.TryParse(origin[i][3], out float close);
                _ = float.TryParse(origin[i][4], out float high);
                _ = int.TryParse(origin[i][5], out int res2);
                w.Add(new()
                {
                    open = open,
                    Close = close,
                    High = high,
                    date = res,
                    Low = low,
                });
                Console.WriteLine("loading...");
            }

            return w;
        }
        public static async Task<List<CandleStickEX>> LoadControlDataScaled(int scale = 1, string? path = null, int amount = 500)
        {
            amount = Math.Max(amount, 500);
            List<List<string>> origin = Extension.ReadCsvToList(path ?? "E:\\AI Test Data\\EURUSD_M5.csv", false).TakeLast(amount).ToList();
            List<CandleStickEX> w = new();
            for (int i = 0; i < amount; i++)
            {


                DateTime.TryParse(origin[i][0], out DateTime res);
                float.TryParse(origin[i][1], out float open);
                float.TryParse(origin[i][2], out float low);
                float.TryParse(origin[i][3], out float close);
                float.TryParse(origin[i][4], out float high);
                int.TryParse(origin[i][5], out int res2);
                w.Add(new()
                {
                    open = (open) * scale,
                    Close = (close) * scale,
                    High = (high) * scale,
                    date = res,
                    Low = (low) * scale,
                });
                Console.WriteLine("loading...");
            }
            w.OrderBy(x => x.date);
            return w;
        }



        public static double CalculateRSI(double[] prices, int period = 20)
        {
            if (prices.Length < period + 1)
            {
                return -1; // Not enough data
            }
            double[] changes = new double[prices.Length - 1];

                for (int i = 1; i < prices.Length; i++)
                {
                    changes[i - 1] = prices[i] - prices[i - 1];
                }



            double avgGain = 0;
            double avgLoss = 0;

            // Calculate initial average gain and loss
            var gains = changes.Take(period).Where(x => x > 0);
            var losses = changes.Take(period).Where(x => x < 0);

            avgGain = gains.Average();
            avgLoss = Math.Abs(losses.Average());

            // Calculate RSI for each period
            for (int i = period; i < changes.Length; i++)
            {
                double currentChange = changes[i];

                if (currentChange > 0)
                {
                    avgGain = ((avgGain * (period - 1)) + currentChange) / period;
                }
                else if (currentChange < 0)
                {
                    avgLoss = ((avgLoss * (period - 1)) + Math.Abs(currentChange)) / period;
                }

                // Avoid division by zero
                double rs = avgGain > 0 && avgLoss > 0 ? avgGain / avgLoss : 0;

                // Calculate RSI
                double rsi = 100 - (100 / (1 + rs));

                // Ensure RSI is within valid range
                return Math.Max(0, Math.Min(rsi, 100));
            }

            // If we reach here, there's no data left
            return -1;
        }


        // Moving Average Convergence Divergence (MACD)
        public static (double macd, double signal, double histogram) CalculateMACD(double[] prices, int fastPeriod = 12, int slowPeriod = 26, int signalPeriod = 9)
        {
            if (prices.Length < slowPeriod + signalPeriod) throw new ArgumentException("Insufficient data");

            double[] ema12 = CalculateEMA(prices, fastPeriod);
            double[] ema26 = CalculateEMA(prices, slowPeriod);

            double[] macdLine = new double[prices.Length];
            for (int i = 0; i < prices.Length; i++) macdLine[i] = ema12[i] - ema26[i];

            double[] signalLine = CalculateEMA(macdLine, signalPeriod);

            int lastIndex = prices.Length - 1;
            double histogram = macdLine[lastIndex] - signalLine[lastIndex];

            return (macdLine[lastIndex], signalLine[lastIndex], histogram);
        }


        public static (double upper, double middle, double lower) CalculateBollingerBands(double[] prices, int period = 20, double multiplier = 2)
        {
            if (prices.Length < period) throw new ArgumentException("Insufficient data");

            double sma = prices.TakeLast(period).Average();
            double stdDev = Math.Sqrt(prices.TakeLast(period).Select(x => Math.Pow(x - sma, 2)).Sum() / period);

            double upperBand = sma + (multiplier * stdDev);
            double lowerBand = sma - (multiplier * stdDev);

            return (upperBand, sma, lowerBand);
        }

        private static double[] CalculateEMA(double[] prices, int period)
        {
            double[] ema = new double[prices.Length];
            double multiplier = 2.0 / (period + 1);

            ema[0] = prices[0];
            for (int i = 1; i < prices.Length; i++)
            {
                ema[i] = (prices[i] - ema[i - 1]) * multiplier + ema[i - 1];
            }

            return ema;
        }

    }
}
