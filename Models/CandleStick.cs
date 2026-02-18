using System;
using System.Collections.Generic;
using System.Linq;
using System.Text;
using System.Threading.Tasks;

namespace TensorflowSDK.Models
{
    public class CandleStick
    {
        public float? Time { get; set; }
        public float? High { get; set; }
        public float? Low { get; set; }
        public float? Close { get; set; }
        public float Spread { get; set; }
        public DateTime? TimeStamp { get; set; }
    }
}
