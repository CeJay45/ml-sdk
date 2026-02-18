using System;
using System.Collections.Generic;
using System.Linq;
using System.Text;
using System.Threading.Tasks;

namespace TensorflowSDK.Models
{
    public class CandleStickEX : CandleStick
    {
        public DateTime? date { get; set; }
        public float? open { get; set; }
    }
}
