using System;
using System.Collections.Generic;
using System.Linq;
using System.Text;
using System.Threading.Tasks;

namespace TensorflowSDK.Models
{
    public class InputDatav1
    {
        public List<CandleStick> prices { get; set; } = new();
        public List<CandleStick>? Feature { get; set; }
        public CandleStick? Label { get; set; }
    }
}
